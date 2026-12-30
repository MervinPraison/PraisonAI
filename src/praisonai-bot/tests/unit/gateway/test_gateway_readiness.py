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
    assert sorted(down.json()["failing"]) == ["channel:discord", "channel:slack"]

    assert recovered.status_code == 200
    assert recovered.json()["degraded"] == []

    assert draining.status_code == 503
    assert draining.json()["failing"] == ["draining"]


def _serve(monkeypatch, gw, scenario):
    """Run ``scenario(client)`` against the app that ``gw`` serves."""
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    httpx = pytest.importorskip("httpx")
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

    async def run():
        await gw.start()
        # A peer elsewhere on the network, so no loopback exemption applies.
        transport = httpx.ASGITransport(app=server.app, client=("203.0.113.7", 1))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as client:
            await scenario(client)

    asyncio.run(run())


def test_ready_reports_a_lasting_loop_delay_only(monkeypatch):
    """Three late timers in a row are "busy"; one is a spike (#8522)."""
    gw = _make_gateway()

    async def scenario(client):
        for delays, busy in [
            ((), False),
            ((0.9, 0.9), False),
            ((0.9, 0.01, 0.9), False),
            ((0.5, 0.6, 0.7), True),
        ]:
            gw._vitals.recent_delays = lambda delays=delays: delays
            answer = await client.get("/ready")
            assert answer.status_code == 200
            assert answer.json()["degraded"] == (["event-loop-busy"] if busy else [])
            assert answer.json().get("retry_after") == (2 if busy else None)
        gw._draining = True
        answer = await client.get("/ready")
        assert answer.status_code == 503
        assert answer.json()["degraded"] == []
        assert "retry_after" not in answer.json()

    _serve(monkeypatch, gw, scenario)


def test_ready_names_channels_to_an_operator_only(monkeypatch):
    """Without the token a probe gets the verdict, as on /health."""
    gw = _make_gateway()
    gw.config.auth_token = token = "a-long-enough-token-for-this-test-1234"

    async def scenario(client):
        gw._channel_supervisor._channels.update(discord=FAILED, slack=FAILED)
        gw._degraded_channels["telegram"] = "credential unavailable"
        probe = await client.get("/ready")
        operator = await client.get("/ready", headers={"Authorization": f"Bearer {token}"})
        assert probe.status_code == operator.status_code == 503
        assert (probe.json()["failing"], probe.json()["degraded"]) == (["channel"], ["channel"])
        assert sorted(operator.json()["failing"]) == ["channel:discord", "channel:slack"]
        assert operator.json()["degraded"] == ["channel:telegram"]

    _serve(monkeypatch, gw, scenario)


def test_a_removed_channel_is_no_longer_degraded():
    """A reload without a channel that had no credential forgets it (#8521)."""
    gw = _make_gateway()
    gw._degraded_channels.update(discord="credential unavailable", slack="credential unavailable")
    asyncio.run(gw._restart_channel("discord", {}))
    assert gw._degraded_channels == {}
    gw._degraded_channels.update(discord="credential unavailable")
    asyncio.run(gw.start_channels({}))
    assert gw._degraded_channels == {}


def test_health_for_client_hides_vitals_without_read_scope():
    """The joined frame follows the READ scope that /metrics needs."""
    gw = _make_gateway()
    gw._client_scopes = {"scoped": {"write"}, "reader": {"read"}}
    gw._vitals = SimpleNamespace(loop_delay=lambda: 0.6, cpu_ratio=lambda: 0.9)
    assert not {"event_loop", "cpu"} & gw._health_for_client("scoped").keys()
    assert {"event_loop", "cpu"} <= gw._health_for_client("reader").keys()
    # No scope policy tracked: as before.
    assert {"event_loop", "cpu"} <= gw._health_for_client("unknown").keys()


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


def test_loop_busy_requires_sustained_lag():
    """Busy reads the watchdog's ack-time history, not endpoint polls.

    Samples are collected by the watchdog when each ack lands, so a
    first-ever /ready poll already sees the full window, equal-valued
    acks each count, and a healthy ack between slow ones is not lost
    just because no poll happened while it was the latest value.
    """
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = SimpleNamespace(last_lag_ms=600.0, lag_samples_ms=(600.0,))
    assert gw._loop_busy() is False  # single sample
    assert gw._loop_busy() is False  # re-read adds no sample
    gw._watchdog.lag_samples_ms = (600.0, 600.0)
    assert gw._loop_busy() is False  # window not full yet
    gw._watchdog.lag_samples_ms = (600.0, 600.0, 600.0)
    assert gw._loop_busy() is True  # equal-valued acks each count
    # Intermittent stalls: healthy acks between slow ones clear busy
    # even if polls only ever observed the slow values.
    gw._watchdog.lag_samples_ms = (601.0, 10.0, 602.0)
    assert gw._loop_busy() is False
    gw._watchdog.lag_samples_ms = (10.0, 601.0, 602.0)
    assert gw._loop_busy() is False
    # Older core without ack history: fall back to the vitals sampler
    # (mixed-version upgrade), never reconstruct from endpoint reads.
    gw._watchdog = SimpleNamespace(last_lag_ms=900.0)
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6, 0.61))
    assert gw._loop_busy() is False  # window not full yet
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6, 0.61, 0.62))
    assert gw._loop_busy() is True
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6, 0.01, 0.62))
    assert gw._loop_busy() is False  # healthy sample in between


def test_loop_busy_without_watchdog_uses_runtime_vitals():
    """No watchdog: sustained lag comes from the vitals sampler samples."""
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = None
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6,))
    assert gw._loop_busy() is False  # single spike
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6, 0.01, 0.61))
    assert gw._loop_busy() is False  # healthy sample in between
    gw._vitals = SimpleNamespace(recent_delays=lambda: (0.6, 0.61, 0.62))
    assert gw._loop_busy() is True


def _ready_client(gw):
    """Start the gateway app in-process (uvicorn captured) for HTTP probes."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock, patch

    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    # starlette.testclient needs httpx and raises RuntimeError without it,
    # which importorskip("starlette.testclient") would not turn into a skip.
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    lock = SimpleNamespace(acquire_lock=Mock(return_value=True), release_lock=Mock())
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture(config):
        server.app = config.app
        return server

    with patch(
        "praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock
    ), patch(
        "praisonai_bot.gateway.port_utils.check_port_available",
        lambda *a: (True, None),
    ), patch("uvicorn.Server", capture):
        asyncio.run(gw.start())
    return TestClient(server.app, base_url="http://127.0.0.1:8765")


def test_ready_degraded_response_over_http():
    """Lag at/above threshold -> 200 + degraded; below -> plain; failing -> 503."""
    from types import SimpleNamespace

    from praisonaiagents.gateway import GatewayConfig

    gw = WebSocketGateway(
        config=GatewayConfig(host="127.0.0.1", port=8765, auth_token="t")
    )
    client = _ready_client(gw)
    gw._watchdog = SimpleNamespace(last_lag_ms=500.0, lag_samples_ms=(500.0,))
    with client:
        # A single lag sample is a spike, not sustained busy.
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert resp.json()["degraded"] == []
        # Full ack history already sustained before this poll: degraded
        # on the first read that sees it, no poll-per-sample needed.
        gw._watchdog.last_lag_ms = 502.0
        gw._watchdog.lag_samples_ms = (500.0, 501.0, 502.0)
        resp = client.get("/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ready"] is True
        assert body["degraded"] == ["event-loop-busy"]
        assert body["retry_after"] == 2

        gw._watchdog.last_lag_ms = 499.0
        gw._watchdog.lag_samples_ms = (501.0, 502.0, 499.0)
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert resp.json()["degraded"] == []
        assert "retry_after" not in resp.json()

        gw._watchdog.last_lag_ms = 900.0
        gw._draining = True
        resp = client.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["ready"] is False
        assert body["degraded"] == []


if __name__ == "__main__":
    test_readiness_startup_pending_before_start()
    test_readiness_ready_when_running()
    test_readiness_draining_flag()
    test_readiness_failed_channel()
    test_paused_channel_does_not_block_readiness()
    test_event_loop_responsive_true()
    test_unhealthy_channels_lists_failed_only()
    test_draining_does_not_report_startup_pending()
    test_draining_reset_clears_ready_after_restart()
    test_health_includes_channel_reason_and_last_inbound()
    test_loop_busy_requires_sustained_lag()
    test_loop_busy_without_watchdog_uses_runtime_vitals()
    test_health_for_client_hides_vitals_without_read_scope()
    test_ready_degraded_response_over_http()
    print("All readiness/liveness tests passed")
