#!/usr/bin/env python3
"""Tests for gateway readiness (/ready) and liveness (/live) probe helpers."""

import asyncio
import sys
from pathlib import Path

# Resolve from the repository root so direct execution finds the packages.
REPO_ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-agents"))
sys.path.insert(0, str(REPO_ROOT / "src" / "praisonai-bot"))

from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.gateway.supervisor import ChannelState, ChannelStatus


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


def test_readiness_failed_channel():
    """A FAILED channel surfaces as channel:<name> in readiness failures."""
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


def test_runtime_vitals_report_cpu_and_loop_delay():
    gw = _make_gateway()
    vitals = gw._runtime_vitals()
    assert vitals["cpu"]["ratio"] >= 0.0
    assert vitals["event_loop"]["delay_ms"] >= 0.0
    assert vitals["event_loop"]["delay_seconds"] == vitals["event_loop"]["delay_ms"] / 1000.0


def test_runtime_vitals_nonzero_watchdog_delay_and_cpu():
    """Controlled nonzero samples: an always-zero sampler must fail here."""
    import time
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = SimpleNamespace(last_lag_ms=750.0)
    # Baseline 2s of wall time and 1s of CPU time in the past -> ratio ~0.5.
    gw._cpu_sample = (time.monotonic() - 2.0, time.process_time() - 1.0)
    vitals = gw._runtime_vitals()
    assert vitals["event_loop"]["delay_ms"] == 750.0
    assert vitals["event_loop"]["delay_seconds"] == 0.75
    assert 0.4 < vitals["cpu"]["ratio"] < 0.6


def test_loop_delay_measured_without_watchdog():
    """Default config has no watchdog; the self-sampler must still see lag."""
    import time

    gw = _make_gateway()
    assert gw._watchdog is None
    gw._is_running = True

    async def scenario():
        assert gw._loop_delay_ms() == 0.0  # starts the sampler
        await asyncio.sleep(0.15)  # let a tick land
        time.sleep(0.3)  # stall the loop past the next tick
        await asyncio.sleep(0.05)
        delay = gw._loop_delay_ms()
        gw._stop_runtime_vitals()
        return delay

    assert asyncio.run(scenario()) > 100.0


def test_loop_lag_sampler_single_and_cancelled_on_stop():
    """Repeated probe reads reuse one sampler; stop cancels it."""
    gw = _make_gateway()

    async def scenario():
        # Not running yet: a probe must not start a sampler that outlives us.
        gw._loop_delay_ms()
        assert gw._loop_lag_handle is None
        gw._is_running = True
        handles = set()
        for _ in range(20):
            gw._loop_delay_ms()
            handles.add(gw._loop_lag_handle)
        assert len(handles) == 1  # no duplicate timers per read
        handle = gw._loop_lag_handle
        gw._is_running = False
        await gw.stop()  # not-running stop still tears the sampler down
        assert handle.cancelled()
        assert gw._loop_lag_handle is None
        assert gw._loop_lag_samples == []
        # A later start can create a fresh sampler.
        gw._is_running = True
        gw._loop_delay_ms()
        assert gw._loop_lag_handle is not None
        assert gw._loop_lag_handle is not handle
        gw._stop_runtime_vitals()

    asyncio.run(scenario())


def test_loop_busy_requires_sustained_lag():
    """One spike never reports busy; a full window >= 500 ms does."""
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = SimpleNamespace(last_lag_ms=600.0)
    assert gw._loop_busy() is False  # single sample
    assert gw._loop_busy() is False  # same ack re-read, not a new sample
    gw._watchdog.last_lag_ms = 601.0
    assert gw._loop_busy() is False  # window not full yet
    gw._watchdog.last_lag_ms = 602.0
    assert gw._loop_busy() is True  # sustained across the window
    gw._watchdog.last_lag_ms = 10.0
    assert gw._loop_busy() is False  # one healthy sample clears it


def test_cpu_baseline_seeded_by_first_health_read():
    """Without a /metrics scrape, /health must still seed the baseline."""
    gw = _make_gateway()
    assert gw._cpu_sample is None
    assert gw._runtime_vitals()["cpu"]["ratio"] == 0.0  # seeds, no window yet
    seeded = gw._cpu_sample
    assert seeded is not None
    gw._runtime_vitals()
    assert gw._cpu_sample == seeded  # later reads do not move it


def test_cpu_baseline_only_advances_on_metrics_scrape():
    """Public /health and /ready reads must not reset the CPU window."""
    import time

    gw = _make_gateway()
    baseline = (time.monotonic() - 2.0, time.process_time() - 1.0)
    gw._cpu_sample = baseline
    gw.health()
    gw._runtime_vitals()
    assert gw._cpu_sample == baseline  # read-only paths leave it alone
    gw.metrics_snapshot()  # the authorized scrape advances it
    assert gw._cpu_sample != baseline
    assert gw._cpu_sample[0] > baseline[0]


def test_metrics_snapshot_exposes_saturation_gauges():
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = SimpleNamespace(last_lag_ms=250.0)
    snap = gw.metrics_snapshot()
    gauges = snap["gauges"]
    assert gauges["gateway_cpu_ratio"] >= 0.0
    assert gauges["gateway_event_loop_delay_seconds"] == 0.25


def test_health_includes_runtime_vitals():
    from types import SimpleNamespace

    gw = _make_gateway()
    gw._watchdog = SimpleNamespace(
        last_lag_ms=125.0,
        armed=False,
        policy=SimpleNamespace(wedge_after_s=30.0),
    )
    data = gw.health()
    assert "cpu" in data["vitals"]
    assert data["vitals"]["event_loop"]["delay_ms"] == 125.0


def _ready_client(gw):
    """Start the gateway app in-process (uvicorn captured) for HTTP probes."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock, patch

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
    gw._watchdog = SimpleNamespace(last_lag_ms=500.0)
    with client:
        # A single lag sample is a spike, not sustained busy.
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert "degraded" not in resp.json()
        gw._watchdog.last_lag_ms = 501.0
        client.get("/ready")
        gw._watchdog.last_lag_ms = 502.0
        resp = client.get("/ready")
        assert resp.status_code == 200
        body = resp.json()
        assert body["ready"] is True
        assert body["degraded"] == ["event-loop-busy"]
        assert body["retry_after"] == 2

        gw._watchdog.last_lag_ms = 499.0
        resp = client.get("/ready")
        assert resp.status_code == 200
        assert "degraded" not in resp.json()
        assert "retry_after" not in resp.json()

        gw._watchdog.last_lag_ms = 900.0
        gw._draining = True
        resp = client.get("/ready")
        assert resp.status_code == 503
        body = resp.json()
        assert body["ready"] is False
        assert "degraded" not in body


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
    test_runtime_vitals_report_cpu_and_loop_delay()
    test_runtime_vitals_nonzero_watchdog_delay_and_cpu()
    test_loop_delay_measured_without_watchdog()
    test_loop_lag_sampler_single_and_cancelled_on_stop()
    test_loop_busy_requires_sustained_lag()
    test_cpu_baseline_seeded_by_first_health_read()
    test_cpu_baseline_only_advances_on_metrics_scrape()
    test_metrics_snapshot_exposes_saturation_gauges()
    test_health_includes_runtime_vitals()
    test_ready_degraded_response_over_http()
    print("All readiness/liveness tests passed")
