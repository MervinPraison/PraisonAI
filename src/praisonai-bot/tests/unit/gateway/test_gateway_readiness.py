#!/usr/bin/env python3
"""Tests for gateway readiness (/ready) and liveness (/live) probe helpers."""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

# Resolve from the repository root so direct execution finds the packages.
REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.gateway.supervisor import ChannelState, ChannelStatus


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    """The gateway saves a generated token at home and exports it: keep both here."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "readiness-test-token-0123456789")


def _make_gateway():
    return WebSocketGateway()


class _FakeBot:
    def __init__(self, is_running=True):
        self.is_running = is_running


def test_readiness_startup_pending_before_start():
    """Not started yet -> readiness reports startup-pending and is not ready."""
    gw = _make_gateway()
    failing = asyncio.run(gw._readiness_failures())
    assert "startup-pending" in failing
    assert failing  # not ready


def test_readiness_ready_when_running():
    """Running and not draining -> ready (no failures)."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_readiness_draining_flag():
    """Draining -> readiness reports draining and is not ready."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = True
    failing = asyncio.run(gw._readiness_failures())
    assert "draining" in failing


def _gateway_with(**channels):
    """A running gateway; each channel is ``(status, bot.is_running)``."""
    gw = _make_gateway()
    gw._is_running = True
    for name, (status, connected) in channels.items():
        gw._channel_supervisor._channels[name] = status
        gw._channel_bots[name] = SimpleNamespace(is_running=connected)
    return gw


FAILED = ChannelStatus(state=ChannelState.FAILED)
RUNNING = ChannelStatus(state=ChannelState.RUNNING)
STOPPED = ChannelStatus(state=ChannelState.STOPPED)
STOPPED_AFTER_ERROR = ChannelStatus(state=ChannelState.STOPPED, last_error="lost")
PAUSED = ChannelStatus(state=ChannelState.PAUSED)
REJECTED = ChannelStatus(state=ChannelState.CREDENTIAL_UNAVAILABLE)
BACKOFF = ChannelStatus(state=ChannelState.RUNNING, next_retry_at=float("inf"))
RETRIED = ChannelStatus(state=ChannelState.RUNNING, next_retry_at=1.0)


@pytest.mark.parametrize("channels, failing, degraded", [
    ({}, [], []),
    # One channel down while another serves.
    ({"a": (FAILED, False), "b": (RUNNING, True)}, [], ["channel:a"]),
    ({"a": (FAILED, False), "b": (RETRIED, True)}, [], ["channel:a"]),
    # A webhook channel is STOPPED but serves once start() has returned.
    ({"a": (FAILED, False), "b": (STOPPED, True)}, [], ["channel:a"]),
    # A FAILED channel blocks when nothing else serves; adapters can keep a
    # stale ``is_running`` after they fail or pause.
    ({"a": (FAILED, True), "b": (FAILED, True)}, ["channel:a", "channel:b"], []),
    ({"a": (FAILED, False), "b": (PAUSED, True)}, ["channel:a"], []),
    ({"a": (FAILED, False), "b": (STOPPED, False)}, ["channel:a"], []),
    ({"a": (FAILED, False), "b": (STOPPED_AFTER_ERROR, True)}, ["channel:a"], []),
    ({"a": (FAILED, False), "b": (RUNNING, False)}, ["channel:a"], ["channel:b"]),
    # Not connected: named, but the other channel keeps the gateway ready.
    ({"a": (RUNNING, True), "b": (RUNNING, False)}, [], ["channel:b"]),
    ({"a": (RUNNING, True), "b": (STOPPED_AFTER_ERROR, False)}, [], ["channel:b"]),
    ({"a": (RUNNING, True), "b": (STOPPED, False)}, [], []),
    ({"a": (FAILED, False), "b": (BACKOFF, True)}, ["channel:a"], ["channel:b"]),
    ({"a": (FAILED, False), "b": (REJECTED, True)}, ["channel:a"], ["channel:b"]),
    # Channels that can recover never block on their own.
    ({"a": (BACKOFF, False), "b": (REJECTED, False)}, [], ["channel:a", "channel:b"]),
])
def test_channel_readiness(channels, failing, degraded):
    gw = _gateway_with(**channels)
    assert gw._channel_readiness() == (failing, degraded)
    assert asyncio.run(gw._readiness_failures()) == failing


def test_channel_skipped_at_startup_is_degraded():
    gw = _gateway_with(b=(RUNNING, True))
    gw._degraded_channels["a"] = "credential unavailable"
    assert gw._channel_readiness() == ([], ["channel:a"])
    gw._channel_supervisor._channels["b"] = FAILED
    assert gw._channel_readiness() == (["channel:b"], ["channel:a"])


def test_uninspectable_supervision_blocks_readiness(monkeypatch):
    gw = _gateway_with(b=(RUNNING, True))

    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(gw._channel_supervisor, "get_all_status", broken)
    assert gw._channel_readiness() == (["channel:supervisor-error"], [])


def test_ready_route_status_and_body(monkeypatch):
    """GET /ready: 200 for a partial outage, 503 once nothing serves."""
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")

    from praisonai_bot.gateway.exec_approval import ExecApprovalManager

    manager = ExecApprovalManager(durable=False)
    monkeypatch.setattr(
        "praisonai_bot.gateway.exec_approval.get_exec_approval_manager", lambda: manager
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available", lambda *a: (True, None)
    )
    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    monkeypatch.setattr("praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock)
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    monkeypatch.setattr("uvicorn.Server", capture)

    async def scenario():
        gw = _make_gateway()
        await gw.start()
        channels = gw._channel_supervisor._channels
        gw._channel_bots["slack"] = SimpleNamespace(is_running=True)
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            channels["slack"] = RUNNING
            channels["discord"] = ChannelStatus(
                state=ChannelState.FAILED, last_error="secret detail"
            )
            partial = await client.get("/ready")
            channels["slack"] = FAILED
            down = await client.get("/ready")
            channels["slack"] = channels["discord"] = RUNNING
            recovered = await client.get("/ready")
            gw._draining = True
            draining = await client.get("/ready")
        return partial, down, recovered, draining

    partial, down, recovered, draining = asyncio.run(scenario())

    assert partial.status_code == 200
    body = partial.json()
    assert (body["ready"], body["failing"], body["degraded"]) == (True, [], ["channel:discord"])
    assert "secret detail" not in partial.text

    assert down.status_code == 503
    assert down.json()["ready"] is False
    assert sorted(down.json()["failing"]) == [
        "all-channels-down", "channel:discord", "channel:slack"
    ]

    assert recovered.status_code == 200
    assert recovered.json()["degraded"] == []

    assert draining.status_code == 503
    assert draining.json()["failing"] == ["draining"]


def test_readiness_failed_channel():
    """With no other channel serving, a FAILED channel blocks readiness."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    failing = asyncio.run(gw._readiness_failures())
    assert "channel:telegram" in failing


def test_failed_channel_degraded_while_another_serves():
    """Issue #8521: one FAILED channel must not 503 a serving gateway."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:discord"]
    assert asyncio.run(gw._readiness_failures()) == []


def test_all_channels_failed_is_hard_failure():
    """No serving channel left -> hard failure, not degraded."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.PAUSED
    )
    failing, degraded = asyncio.run(gw._readiness_state())
    assert "channel:telegram" in failing
    assert "all-channels-down" in failing
    assert degraded == []


def test_credential_and_skipped_channels_are_degraded_not_failing():
    """Credential-unavailable / skipped channels surface as degraded."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["slack"] = ChannelStatus(
        state=ChannelState.CREDENTIAL_UNAVAILABLE
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    gw._degraded_channels["discord"] = "credential unavailable"
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:discord", "channel:slack"]


def test_supervisor_error_fails_closed():
    """Uninspectable supervision stays a hard failure."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False

    def _boom():
        raise RuntimeError("supervisor down")

    gw._channel_supervisor.get_all_status = _boom
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == ["channel:supervisor-error"]
    assert degraded == []


def test_paused_channel_does_not_block_readiness():
    """A PAUSED channel does not block readiness."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["slack"] = ChannelStatus(
        state=ChannelState.PAUSED
    )
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_event_loop_responsive_true():
    """A free event loop is reported responsive."""
    gw = _make_gateway()
    assert asyncio.run(gw._event_loop_responsive()) is True


def test_unhealthy_channels_lists_failed_only():
    gw = _make_gateway()
    gw._channel_supervisor._channels["a"] = ChannelStatus(state=ChannelState.FAILED)
    gw._channel_supervisor._channels["b"] = ChannelStatus(state=ChannelState.RUNNING)
    names = [n for n, _ in gw._unhealthy_channels()]
    assert names == ["a"]


def test_draining_does_not_report_startup_pending():
    """After shutdown, readiness reports only draining, not startup-pending."""
    gw = _make_gateway()
    gw._draining = True
    gw._is_running = False
    failing = asyncio.run(gw._readiness_failures())
    assert "draining" in failing
    assert "startup-pending" not in failing


def test_draining_reset_clears_ready_after_restart():
    """Re-running start()'s reset on a stopped instance clears the draining flag."""
    gw = _make_gateway()
    gw._is_running = False
    gw._draining = True
    # Emulate the reset performed at the top of start().
    gw._draining = False
    gw._is_running = True
    failing = asyncio.run(gw._readiness_failures())
    assert failing == []


def test_health_includes_channel_reason_and_last_inbound():
    """Per-channel /health rows expose reason, ok, and gateway last_inbound_at."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._started_at = time.time()
    gw._last_inbound_ts = time.time()

    class _FakeBot:
        platform = "slack"
        is_running = True
        _started_at = time.time()
        _last_inbound_activity = time.time()

        def _active_run_count(self):
            return 0

    gw._channel_bots["slack"] = _FakeBot()
    health = gw.health()

    assert "last_inbound_at" in health
    ch = health["channels"]["slack"]
    assert "reason" in ch
    assert "ok" in ch
    assert "last_activity" in ch



def test_running_supervision_without_transport_is_not_serving():
    """RUNNING is set before transport start and kept through backoff.

    A channel whose bot never came up must not mask another channel's
    hard failure: readiness stays 503-tier.
    """
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.FAILED
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert "channel:discord" in failing
    assert "all-channels-down" in failing
    assert degraded == []


def test_prune_degraded_channels_drops_removed_only():
    """Reload removing a skipped channel clears its degraded marker."""
    gw = _make_gateway()
    gw._degraded_channels["discord"] = "credential unavailable"
    gw._degraded_channels["slack"] = "credential unavailable"
    gw._prune_degraded_channels({"slack": {}})
    assert gw._degraded_channels == {"slack": "credential unavailable"}


def test_redact_readiness_hides_channel_names():
    """Unauthenticated /ready keeps the verdict, not channel names."""
    failing, degraded = WebSocketGateway._redact_readiness(
        ["channel:discord", "all-channels-down"],
        ["channel:slack", "channel:discord"],
    )
    assert failing == ["channel", "all-channels-down"]
    assert degraded == ["channel"]


def test_single_running_channel_without_transport_is_not_ready():
    """Only channel RUNNING but transport down -> 503 tier, not ready.

    Supervision marks RUNNING before the transport starts and keeps it
    through recoverable-error backoff; with nothing serving, /ready
    must not report 200 just because no channel is FAILED yet.
    """
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == ["channel:telegram", "all-channels-down"]
    assert degraded == []


def test_not_serving_channel_degraded_while_another_serves():
    """A backoff channel stays visible as degraded, gateway keeps 200."""
    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_supervisor._channels["discord"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=True)
    gw._channel_bots["discord"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:discord"]


def test_backoff_channel_stays_degraded_without_serving_channel():
    """A channel waiting out a scheduled retry can recover on its own:
    degraded, never a hard failure by itself (main's #8535 contract)."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING, next_retry_at=time.time() + 60
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:telegram"]


def test_retry_attempt_in_progress_stays_degraded():
    """next_retry_at is when the attempt starts, not when it finishes:
    while the only channel reconnects, /ready must not flap to 503."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING, next_retry_at=time.time() - 5
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:telegram"]


def test_stuck_retry_attempt_is_not_ready():
    """A retry attempt still not serving long past its start is down."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING, next_retry_at=time.time() - 120
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == ["channel:telegram", "all-channels-down"]
    assert degraded == []


def test_first_connect_within_grace_stays_degraded():
    """Initial connect right after gateway start is not a hard failure."""
    import time

    gw = _make_gateway()
    gw._is_running = True
    gw._draining = False
    gw._started_at = time.time()
    gw._channel_supervisor._channels["telegram"] = ChannelStatus(
        state=ChannelState.RUNNING
    )
    gw._channel_bots["telegram"] = _FakeBot(is_running=False)
    failing, degraded = asyncio.run(gw._readiness_state())
    assert failing == []
    assert degraded == ["channel:telegram"]


if __name__ == "__main__":
    # Delegate to pytest so direct execution runs every test in this
    # file -- fixtures and parametrized cases included -- instead of
    # silently skipping (or crashing on) the ones needing arguments.
    raise SystemExit(pytest.main([__file__, "-q"]))
