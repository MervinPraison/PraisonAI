import asyncio
from types import SimpleNamespace

import pytest
from praisonai_bot import SessionBridge
from praisonai_bot.bots.slack import SlackBot
from praisonai_bot.bridge.sources import slack_middleware
from praisonaiagents.bots import BotConfig


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    from praisonai_bot.gateway import pairing

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))


@pytest.fixture
def route(tmp_path):
    return {
        "source": "slack",
        "workspace": "TWORK",
        "channel": "CTEAM",
        "authors": ["UALICE"],
        "slug": "example",
        "session_id": "desktop",
        "directory": str(tmp_path / "private"),
    }


def event(**changes):
    return {
        "team_id": "TWORK",
        "type": "event_callback",
        "event": {
            "type": "message",
            "user": "UALICE",
            "channel": "CTEAM",
            "ts": "1700000000.000001",
            "text": "private raw content",
            **changes,
        },
    }


def listener(bridge, decision=None, **config):
    pytest.importorskip("slack_bolt")
    bot = SlackBot(
        "example",
        session_bridge=bridge,
        config=BotConfig(token="example", **{"allowed_users": ["UALICE"], **config}),
    )
    bot.fire_message_received = lambda _: decision or {}
    return slack_middleware(bot, bot._session_bridge)


async def dispatch(middleware, body):
    async def next_handler():
        return SimpleNamespace(status=299)

    return (await middleware(body=body, next=next_handler)).status


async def test_slack_exclusive_retry_and_privacy(route):
    bridge = SessionBridge(**route)
    handle = listener(bridge)
    assert await dispatch(handle, event(channel="COTHER")) == 299
    for changes in (
        {"user": "UBOB"},
        {"user": "B123"},
        {"app_id": "A123"},
        {"bot_id": "B123"},
        {"subtype": "message_changed"},
        {"type": "app_mention"},
        {"subtype": "message_deleted"},
        {"ts": "broken"},
    ):
        assert await dispatch(handle, event(**changes)) == 200
    await dispatch(handle, {**event(), "team_id": "TOTHER"})
    await dispatch(listener(bridge, allowed_users=[]), event())
    await dispatch(listener(bridge, allowed_channels=["COTHER"]), event())
    await dispatch(listener(bridge, {"drop": True}), event())
    assert bridge.status() == {}
    for _ in range(2):
        assert (
            await dispatch(
                handle,
                event(
                    subtype="file_share", text="", files=[{"url_private": "private"}]
                ),
            )
            == 200
        )
    assert bridge.status() == {"pending": 1}
    assert SessionBridge(**{**route, "session_id": "other"}).claim() is None
    assert SessionBridge(**{**route, "channel": "COTHER"}).claim() is None
    assert SessionBridge(**{**route, "authors": ["UBOB"]}).claim() is None
    claim = bridge.claim()
    assert "https://example.slack.com/archives/CTEAM/p1700000000000001" in claim.prompt
    assert "private" not in claim.prompt and "attachment" in claim.prompt
    assert not bridge.claim()
    assert not bridge.confirm("other", "turn")
    assert bridge.confirm(claim.id, "turn")
    assert bridge.status() == {"sent": 1}


class Destination:
    session_id = "desktop"
    provider = "codex"
    available = False

    def __init__(self):
        self.prompts = []

    result = "inProgress"

    async def ready(self):
        return self.available

    async def submit(self, prompt):
        self.prompts.append(prompt)
        return "turn123"

    async def outcome(self, turn_id):
        assert turn_id == "turn123"
        return self.result


async def test_recovery_and_budget(route):
    route.update(mode="draft", include_text=True, batch_size=2, daily_limit=1)
    bridge = SessionBridge(**route)
    handler = listener(bridge, {"content": "redacted"})
    for index in range(3):
        await dispatch(handler, event(ts=f"170000000{index}.000001"))
    assert "redacted" not in str(bridge.pending())
    dest = Destination()
    dest.prompts = []
    assert await bridge.step(dest) == "busy"
    dest.available = True
    assert await bridge.step(dest) == "submitted"
    assert bridge.status() == {"submitted": 2, "pending": 1}
    [prompt] = dest.prompts
    assert prompt.count("redacted") == 2 and "private raw" not in prompt
    restarted = SessionBridge(**route)
    assert await restarted.step(dest) == "inProgress"
    dest.result = "completed"
    assert await restarted.step(dest) == "sent"
    assert await restarted.step(dest) == "limited"
    assert len(dest.prompts) == 1
    assert restarted.status() == {"sent": 2, "pending": 1}


async def test_ambiguous_never_replays(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    dest = Destination()
    dest.available = True

    async def lost(prompt):
        raise ConnectionError

    dest.submit = lost
    with pytest.raises(ConnectionError):
        await bridge.step(dest)
    assert await SessionBridge(**route).step(dest) == "uncertain"
    assert bridge.status() == {"uncertain": 1}
    dest.session_id = "other"
    with pytest.raises(ValueError):
        await bridge.step(dest)


async def test_atomic_claim(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    claimed = await asyncio.gather(
        *(asyncio.to_thread(SessionBridge(**route).claim) for _ in range(5))
    )
    assert sum(bool(c) for c in claimed) == 1


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "auto"},
        {"include_text": "false"},
        {"mode": "draft"},
        {"authors": []},
        {"authors": "UALICE"},
        {"daily_limit": 0},
        {"channel": "DSECRET"},
        {"slug": "bad/domain"},
        {"session_id": "${MISSING}"},
    ],
)
def test_invalid_routes_fail_closed(route, overrides):
    with pytest.raises(ValueError):
        SessionBridge(**{**route, **overrides})


async def test_review_required_and_thread_locked(route):
    from unittest.mock import AsyncMock

    bridge = SessionBridge(**route, mode="draft", include_text=True)
    await dispatch(listener(bridge), event(thread_ts="1700000000.000000"))
    claim = bridge.claim()
    assert bridge.confirm(claim.id, "turn1")
    client = AsyncMock()
    client.auth_test.return_value = {"team_id": "TOTHER"}
    mid = "1700000000.000001"
    with pytest.raises(ValueError):
        await bridge.approve(mid, "reviewed", client=client)
    with pytest.raises(ValueError):
        await bridge.approve(mid, "reviewed", client=client, confirmed=True)
    client.auth_test.return_value = {"team_id": "TWORK"}
    client.chat_postMessage.return_value = {
        "channel": "CTEAM",
        "ts": "1700000002.000001",
    }
    with pytest.raises(ValueError):
        await bridge.approve(
            "1700000099.000001", "reviewed", client=client, confirmed=True
        )
    client.chat_postMessage.assert_not_awaited()
    await bridge.approve(mid, "reviewed", client=client, confirmed=True)
    with pytest.raises(ValueError):
        await bridge.approve(mid, "reviewed", client=client, confirmed=True)
    client.chat_postMessage.assert_awaited_once()
    sent = client.chat_postMessage.call_args.kwargs
    assert sent["thread_ts"] == "1700000000.000000"
    assert sent["channel"] == "CTEAM" and sent["text"] == "reviewed"


async def test_bolt_failure_is_not_acknowledged(route, monkeypatch):
    bridge = SessionBridge(**route)

    async def broken(*args, **kwargs):
        raise OSError("storage unavailable")

    monkeypatch.setattr(bridge._queue, "enqueue", broken)
    assert await dispatch(listener(bridge), event()) == 503


@pytest.mark.parametrize(
    "source,workspace,channel", [("discord", "11", "22"), ("telegram", "-11", "-11")]
)
async def test_normalized_sources(source, workspace, channel, tmp_path):
    from praisonai_bot.bridge.sources import intercept
    from praisonaiagents.bots import BotChannel, BotMessage, BotUser

    bridge = SessionBridge(
        source=source,
        workspace=workspace,
        channel=channel,
        authors=["23"],
        session_id="test",
        directory=str(tmp_path / "private"),
        include_threads=False,
        keywords=["issue"],
    )
    bot = SimpleNamespace(
        _session_bridge=bridge,
        config=BotConfig(token="test", allowed_users=["23"]),
        fire_message_received=lambda message: {},
    )
    msg = BotMessage(
        message_id="101",
        sender=BotUser(user_id="23"),
        channel=BotChannel(channel_id=channel),
        content="routine",
    )
    assert await intercept(bot, msg, workspace=workspace)
    assert bridge.status() == {}
    msg.content = "Issue found"
    msg.thread_id = "100"
    await intercept(bot, msg, workspace=workspace)
    assert bridge.status() == {}
    msg.thread_id = None
    await intercept(bot, msg, workspace=workspace)
    assert bridge.status() == {"pending": 1}


@pytest.mark.parametrize("include_text", [False, True])
async def test_gateway_yaml_and_cli(tmp_path, route, include_text):
    pytest.importorskip("slack_bolt")
    import json

    import yaml
    from praisonai_bot.cli.commands.gateway import app
    from praisonai_bot.gateway.server import WebSocketGateway
    from typer.testing import CliRunner

    route.pop("source")
    route["include_text"] = include_text
    cfg = {
        "platform": "slack",
        "token": "sample",
        "allowed_users": ["UALICE"],
        "session_bridge": route,
    }
    path = tmp_path / "gateway.yaml"
    path.write_text(
        yaml.safe_dump(
            {"agents": {"default": {"name": "agent"}}, "channels": {"slack": cfg}}
        )
    )
    gateway = WebSocketGateway(host="127.0.0.1", port=8888)
    channel = gateway.load_gateway_config(str(path))["channels"]["slack"]
    bot = gateway._build_channel_adapter(
        "slack",
        "sample",
        None,
        BotConfig(token="sample", allowed_users=["UALICE"]),
        channel,
    )
    assert isinstance(bot._session_bridge, SessionBridge)
    await dispatch(slack_middleware(bot, bot._session_bridge), event())
    runner = CliRunner()

    def run(*args):
        return runner.invoke(app, ["bridge", "-c", str(path), *args])

    assert run("claim", "--session", "wrong").exit_code != 0
    assert json.loads(run("status").stdout)["counts"] == {"pending": 1}
    assert len(json.loads(run("pending").stdout)) == 1
    if include_text:
        assert run("claim", "--session", "desktop").exit_code != 0
        assert bot._session_bridge.status() == {"pending": 1}
    assert not bot._session_bridge.pending()[0]["attachment"]
    flags = ["--allow-text"] if include_text else []
    batch = json.loads(run("claim", "--session", "desktop", *flags).stdout)
    assert batch["session_id"] == "desktop"
    assert run("confirm", batch["id"], "host-turn").exit_code == 0
    assert json.loads(run("status").stdout)["counts"] == {"sent": 1}


async def test_real_bolt_socket_dispatch_without_network(route, monkeypatch):
    pytest.importorskip("slack_bolt")
    import logging
    from unittest.mock import AsyncMock

    from slack_bolt.adapter.socket_mode.async_handler import AsyncSocketModeHandler
    from slack_sdk.socket_mode.request import SocketModeRequest
    from slack_sdk.web.async_client import AsyncWebClient

    bridge = SessionBridge(**route)
    bot = SlackBot(
        "xoxb-example",
        app_token="xapp-example",
        session_bridge=bridge,
        config=BotConfig(token="example", allowed_users=["UALICE"]),
    )
    auth = {
        "ok": True,
        "team_id": "TWORK",
        "user": "demo",
        "user_id": "UBOT",
        "bot_id": "BBOT",
        "url": "https://example.slack.com/",
    }
    from slack_sdk.web.async_slack_response import AsyncSlackResponse

    response = AsyncSlackResponse(
        client=None,
        http_verb="POST",
        api_url="https://example.invalid",
        req_args={},
        data=auth,
        headers={},
        status_code=200,
    )
    monkeypatch.setattr(AsyncWebClient, "auth_test", AsyncMock(return_value=response))

    async def replay(handler):
        async def ack(response):
            assert bridge.status() == {"pending": 1}

        socket = SimpleNamespace(
            send_socket_mode_response=AsyncMock(side_effect=ack),
            logger=logging.getLogger("bridge"),
        )
        for i in range(2):
            await handler.handle(
                socket,
                SocketModeRequest(
                    type="events_api",
                    envelope_id=str(i),
                    payload=event(subtype="file_share", files=[{"name": "example"}]),
                ),
            )
        assert socket.send_socket_mode_response.await_count == 2
        await handler.close_async()

    monkeypatch.setattr(AsyncSocketModeHandler, "start_async", replay)
    await bot.start()
    await bot.stop()


@pytest.mark.network
async def test_optional_agent_drafts_synthetic_update(route):
    """Only synthetic text is shared. No Slack client or messaging tool is attached."""
    import os

    if os.environ.get("PRAISONAI_AGENTIC_TEST") != "1" or not os.getenv(
        "OPENAI_API_KEY"
    ):
        pytest.skip("Opt in to the live drafting test")
    from praisonaiagents import Agent

    bridge = SessionBridge(**route, mode="draft", include_text=True)
    await dispatch(listener(bridge), event(text="Build ORCHID-17 passed on Linux."))
    batch = bridge.claim()
    agent = Agent(
        name="Reviewer",
        instructions="Draft a single short reply mentioning the exact build ID. Never claim to have sent it.",
        llm="gpt-4o-mini",
        tools=[],
    )
    draft = await asyncio.to_thread(agent.start, batch.prompt)
    assert "ORCHID-17" in str(draft)
    assert bridge.status() == {"uncertain": 1}  # drafting never confirms or sends


async def test_manual_dismiss_preserves_deduplication(route):
    from praisonaiagents.gateway import SessionDestinationProtocol

    assert isinstance(Destination(), SessionDestinationProtocol)
    bridge = SessionBridge(**route)
    handler = listener(bridge)
    await dispatch(handler, event())
    batch = bridge.claim()
    with pytest.raises(ValueError):
        bridge.dismiss(batch.id)
    assert bridge.dismiss(batch.id, confirmed=True)
    await dispatch(handler, event())
    assert bridge.status() == {"failed": 1}
    assert not bridge.claim()


async def test_explicit_access_restrictions_win_over_open_default(route):
    bridge = SessionBridge(**route)
    await dispatch(
        listener(bridge, allowed_users=["UOTHER"], unknown_user_policy="allow"), event()
    )
    assert bridge.status() == {}


async def test_dismiss_unrecoverable_submitted_turn(route):
    bridge = SessionBridge(**route)
    handle = listener(bridge)
    await dispatch(handle, event())
    dest = Destination()
    dest.available = True
    assert await bridge.step(dest) == "submitted"
    dest.result = "unknown"
    assert await bridge.step(dest) == "unknown"
    receipt = bridge.receipt()
    assert not bridge.dismiss(receipt["id"], confirmed=True)
    assert not bridge.dismiss(receipt["id"], confirmed=True, turn="wrong")
    assert bridge.dismiss(receipt["id"], confirmed=True, turn=receipt["turn"])
    await dispatch(handle, event(ts="1700000001.000001"))
    assert bridge.claim() is not None
    assert len(dest.prompts) == 1


async def test_worker_pauses_without_reconnecting_on_unacknowledged_claim(
    route, monkeypatch
):
    bridge = SessionBridge(**route, socket="/tmp/example.sock", exclusive_session=True)
    await dispatch(listener(bridge), event())
    assert bridge.claim()

    def unexpected_connect(self):
        pytest.fail("Unacknowledged submissions require operator inspection")

    monkeypatch.setattr(SessionBridge, "connect", unexpected_connect)
    assert [state async for state in bridge.run(once=True)] == ["uncertain"]


@pytest.mark.parametrize(
    "policy",
    [
        {"enabled": False},
        {"allowed_users": ["UOTHER"]},
        {"allowed_channels": ["COTHER"]},
    ],
)
async def test_cli_checks_current_channel_policy(route, tmp_path, policy):
    import yaml
    from praisonai_bot.cli.commands.gateway import app
    from typer.testing import CliRunner

    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    route.pop("source")
    cfg = {
        "platform": "slack",
        "token": "local",
        "allowed_users": ["UALICE"],
        "session_bridge": route,
        **policy,
    }
    path = tmp_path / "review.yaml"
    path.write_text(
        yaml.safe_dump(
            {"agents": {"default": {"name": "agent"}}, "channels": {"slack": cfg}}
        )
    )
    result = CliRunner().invoke(
        app, ["bridge", "-c", str(path), "claim", "--session", "desktop"]
    )
    assert result.exit_code != 0
    assert bridge.status() == {"pending": 1}


async def test_worker_no_longer_owns_claim_after_operator_resolution(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    dest = Destination()
    dest.available = True
    assert await bridge.step(dest) == "submitted"

    async def observed(turn):
        receipt = bridge.receipt()
        assert bridge.confirm(receipt["id"], turn)
        return "failed"

    dest.outcome = observed
    assert await bridge.step(dest) == "resolved"
    assert bridge.status() == {"sent": 1}


def test_worker_stops_when_access_policy_changes(route, tmp_path, monkeypatch):
    import yaml
    from praisonai_bot.cli.commands.gateway import app
    from typer.testing import CliRunner

    path = tmp_path / "worker.yaml"
    route.pop("source")
    cfg = {
        "platform": "slack",
        "token": "sample",
        "allowed_users": ["UALICE"],
        "session_bridge": route,
    }
    route["socket"] = "/tmp/example.sock"
    route["exclusive_session"] = True
    path.write_text(
        yaml.safe_dump(
            {"agents": {"default": {"name": "agent"}}, "channels": {"slack": cfg}}
        )
    )

    async def change_policy(_interval):
        if path.read_text() == "channels: {}":
            pytest.fail("Worker continued after a policy edit")
        path.write_text("channels: {}")

    monkeypatch.setattr(asyncio, "sleep", change_policy)
    result = CliRunner().invoke(app, ["bridge", "-c", str(path), "start"])
    assert result.exit_code != 0
    assert "configuration changed" in result.output.lower()


async def test_worker_survives_a_transient_storage_lock(route, monkeypatch):
    import sqlite3

    bridge = SessionBridge(**route, socket="/tmp/test.sock", exclusive_session=True)

    def locked(self):
        raise sqlite3.OperationalError("locked")

    monkeypatch.setattr(SessionBridge, "receipt", locked)
    assert [v async for v in bridge.run(once=True)] == ["unavailable"]


async def test_permission_change_while_waiting_for_destination(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    dest = Destination()
    permitted = True

    async def ready():
        nonlocal permitted
        permitted = False
        return True

    def check():
        if not permitted:
            raise ValueError("route disabled")

    dest.ready = ready
    with pytest.raises(ValueError, match="route disabled"):
        await bridge.step(dest, check_policy=check)
    assert bridge.status() == {"pending": 1}
    assert not dest.prompts


async def test_confirmed_rejection_retries_without_blocking_other_messages(
    route, monkeypatch
):
    import time

    bridge = SessionBridge(**route, batch_size=1)
    handler = listener(bridge)
    await dispatch(handler, event())
    await dispatch(handler, event(ts="1700000000.000002"))
    dest = Destination()
    dest.available = True

    async def refused(prompt):
        return False

    dest.submit = refused
    assert await bridge.step(dest) == "rejected"
    assert bridge.receipt() is None
    assert bridge.status() == {"pending": 2}
    batch = bridge.claim()
    assert "1700000000.000002" in batch.prompt
    assert bridge.confirm(batch.id, "turn2")
    now = time.time()
    for retry in (1, 2):
        monkeypatch.setattr(time, "time", lambda retry=retry: now + retry * 120)
        assert await bridge.step(dest) == "rejected"
    assert bridge.status() == {"failed": 1, "sent": 1}


async def test_storage_runs_outside_event_loop(route, monkeypatch):
    import threading
    from pathlib import Path

    from praisonai_bot.bridge.store import SessionOutbox

    bridge = SessionBridge(**route)
    assert not Path(route["directory"]).exists()
    loop_thread = threading.get_ident()
    original = SessionOutbox._connect

    def checked(self):
        assert threading.get_ident() != loop_thread
        return original(self)

    monkeypatch.setattr(SessionOutbox, "_connect", checked)
    await dispatch(listener(bridge), event())
    dest = Destination()
    dest.available = True
    assert await bridge.step(dest) == "submitted"
    dest.result = "completed"
    assert await bridge.step(dest) == "sent"


async def test_telegram_adapter_consumes_authorized_message(tmp_path):
    from praisonai_bot.bots.telegram import (
        TelegramBot,
        process_inbound_telegram_message,
    )

    bot = TelegramBot(
        "example",
        config=BotConfig(allowed_users=["23"]),
        session_bridge={
            "workspace": "-11",
            "channel": "-11",
            "authors": ["23"],
            "session_id": "desk",
            "directory": str(tmp_path / "tg"),
        },
    )
    msg = SimpleNamespace(
        chat=SimpleNamespace(id=-11, type="group", title="tests"),
        message_id=42,
        text="hello",
        photo=[object()],
        voice=None,
        audio=None,
        date=None,
        message_thread_id=None,
        from_user=SimpleNamespace(
            id=23, first_name="test", is_bot=False, username="test"
        ),
    )
    assert (
        await process_inbound_telegram_message(SimpleNamespace(message=msg), bot)
        is None
    )
    assert bot._session_bridge.status() == {"pending": 1}
    assert bot._session_bridge.pending()[0]["attachment"]


async def test_discord_adapter_consumes_authorized_message(tmp_path, monkeypatch):
    import sys
    from unittest.mock import AsyncMock, MagicMock

    from praisonai_bot.bots.discord import DiscordBot

    handlers = {}
    client = SimpleNamespace(
        user=None,
        start=AsyncMock(),
        event=lambda fn: handlers.setdefault(fn.__name__, fn),
    )
    discord = MagicMock()
    discord.ext.commands.Bot.return_value = client
    monkeypatch.setitem(sys.modules, "discord", discord)
    monkeypatch.setitem(sys.modules, "discord.ext", discord.ext)
    bot = DiscordBot(
        "example",
        config=BotConfig(allowed_users=["23"]),
        session_bridge={
            "workspace": "11",
            "channel": "22",
            "authors": ["23"],
            "session_id": "desk",
            "directory": str(tmp_path / "dc"),
        },
    )
    await bot.start()
    msg = SimpleNamespace(
        guild=SimpleNamespace(id=11),
        attachments=[object()],
        channel=SimpleNamespace(id=22),
        id=42,
        content="hello",
        created_at=None,
        author=SimpleNamespace(id=23, name="test", display_name="test", bot=False),
    )
    await handlers["on_message"](msg)
    assert bot._session_bridge.status() == {"pending": 1}
    assert bot._session_bridge.pending()[0]["attachment"]


async def test_live_claim_cannot_be_dismissed_or_confirmed(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    dest = Destination()
    dest.available = True

    async def submit(prompt):
        batch = bridge.receipt()["id"]
        assert not bridge.dismiss(batch, confirmed=True)
        assert not bridge.confirm(batch, "wrong")
        return "mine"

    dest.submit = submit
    assert await bridge.step(dest) == "submitted"
    assert bridge.receipt()["turn"] == "mine"


async def test_policy_change_after_claim_does_not_leave_an_uncertain_batch(route):
    bridge = SessionBridge(**route)
    await dispatch(listener(bridge), event())
    dest = Destination()
    dest.available = True

    def validate():
        if bridge.receipt():
            raise ValueError("permissions changed")

    with pytest.raises(ValueError, match="permissions changed"):
        await bridge.step(dest, check_policy=validate)
    assert not dest.prompts
    assert bridge.receipt() is None
    assert bridge.status() == {"pending": 1}


async def test_retired_route_can_be_closed_without_exposing_its_payload(route):
    previous = SessionBridge(**route, include_text=True)
    await dispatch(listener(previous), event())
    batch = previous.claim()
    current = SessionBridge(**route)
    await dispatch(listener(current), event(ts="1700000000.000002"))
    assert current.receipt() is None
    assert current.blocker() == {"id": batch.id, "turn": None, "state": "uncertain"}
    assert not current.dismiss(batch.id, confirmed=True)
    assert current.dismiss(batch.id, confirmed=True, previous_route=True)
    assert current.claim()


async def test_structured_content_is_never_stringified(route):
    bridge = SessionBridge(**route, include_text=True)
    handle = listener(bridge, {"content": {"hidden": "secret"}})
    assert await dispatch(handle, event()) == 200
    assert "secret" not in bridge.claim().prompt


def test_platform_and_policy_match_gateway_normalization(route):
    from praisonai_bot.bridge.sources import gateway_route

    route.pop("source")
    assert (
        gateway_route(
            "team",
            {
                "platform": " Slack ",
                "unknown_user_policy": " ALLOW ",
                "session_bridge": route,
            },
        ).source
        == "slack"
    )


def test_shared_chat_requires_host_handoff(route):
    with pytest.raises(ValueError, match="exclusive_session"):
        SessionBridge(**route, socket="/tmp/own.sock").connect()


async def test_renew_reply_only_after_proven_refusal(route):
    from unittest.mock import AsyncMock

    bridge = SessionBridge(**route, mode="draft", include_text=True)
    await dispatch(listener(bridge), event())
    assert bridge.confirm(bridge.claim().id, "verified")
    client = AsyncMock()
    client.auth_test.return_value = {"team_id": "TWORK"}
    error = RuntimeError("missing scope")
    error.response = {"ok": False, "error": "missing_scope"}
    client.chat_postMessage.side_effect = [error, TimeoutError()]
    mid = "1700000000.000001"

    def revoked():
        raise ValueError("access revoked")

    with pytest.raises(ValueError, match="access revoked"):
        await bridge.approve(
            mid, "reviewed", client=client, confirmed=True, check_policy=revoked
        )
    client.chat_postMessage.assert_not_awaited()
    for fault in (RuntimeError, TimeoutError, ValueError):
        with pytest.raises(fault):
            await bridge.approve(mid, "reviewed", client=client, confirmed=True)
    assert client.chat_postMessage.await_count == 2
