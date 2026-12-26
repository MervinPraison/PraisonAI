"""Event-loop delay and CPU use on /metrics and /health (#8522)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from praisonai_bot.gateway import vitals
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.gateway.vitals import INTERVAL, WINDOW, RuntimeVitals

DELAY, CPU = "gateway_event_loop_delay_seconds", "gateway_cpu_ratio"


class FakeLoop:
    """A clock and one pending timer; ``fire(late)`` runs it ``late`` seconds late."""

    def __init__(self):
        self.now, self.pending, self.cancelled = 100.0, None, False

    def time(self):
        return self.now

    def call_at(self, when, callback, *args):
        self.pending = (when, callback, args)
        return self

    def cancel(self):
        self.cancelled = True

    def fire(self, late=0.0):
        when, callback, args = self.pending
        self.now = when + late
        callback(*args)


@pytest.fixture
def cpu(monkeypatch):
    """CPU seconds the process has used; set ``cpu[0]``."""
    used = [7.0]
    monkeypatch.setattr(vitals, "process_time", lambda: used[0])
    return used


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    from praisonaiagents.gateway.config import GatewayConfig, SessionConfig

    monkeypatch.chdir(tmp_path)
    for var in ("PRAISONAI_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    return WebSocketGateway(config=GatewayConfig(session_config=SessionConfig(persist=False)))


def test_reports_the_longest_delay_and_the_cpu_use_of_the_window(cpu):
    loop, sampler = FakeLoop(), RuntimeVitals()
    sampler.start(loop)
    assert sampler.loop_delay() is None and sampler.cpu_ratio() is None

    cpu[0] += 0.5
    loop.fire(late=1.5)  # 2 seconds after the start
    assert sampler.loop_delay() == pytest.approx(1.5)
    assert sampler.cpu_ratio() == pytest.approx(0.25)

    loop.fire()  # a prompt timer does not hide the stall from the next scrape
    assert sampler.loop_delay() == pytest.approx(1.5)

    for _ in range(int(WINDOW / INTERVAL) + 1):
        loop.fire()
    assert sampler.loop_delay() == pytest.approx(0.0)
    assert sampler.cpu_ratio() == pytest.approx(0.0)


def test_the_window_is_a_minute_on_a_slow_loop_too(cpu):
    loop, sampler = FakeLoop(), RuntimeVitals()
    sampler.start(loop)
    cpu[0] += 2
    loop.fire(late=1.5)
    assert sampler.cpu_ratio() == pytest.approx(1.0)
    for _ in range(int(WINDOW / 2) + 1):
        loop.fire(late=1.5)
    assert sampler.cpu_ratio() == pytest.approx(0.0)
    assert sampler.loop_delay() == pytest.approx(1.5)


def test_a_restart_does_not_count_the_time_in_between(cpu):
    loop, sampler = FakeLoop(), RuntimeVitals()
    sampler.start(loop)
    loop.fire(late=3)
    sampler.stop()
    sampler.stop()
    assert loop.cancelled and sampler.loop_delay() is None

    loop.now += 1000
    cpu[0] += 900
    sampler.start(loop)
    loop.fire()
    assert sampler.loop_delay() == pytest.approx(0.0)
    assert sampler.cpu_ratio() == pytest.approx(0.0)


def test_nothing_is_reported_before_it_is_measured(gateway):
    health = gateway.health()
    assert "event_loop" not in health and "cpu" not in health
    gauges = gateway.metrics_snapshot()["gauges"]
    assert DELAY not in gauges and CPU not in gauges


def test_pressure_uses_the_latest_delay_without_a_watchdog(gateway):
    class Outbox:
        def try_depth_snapshot(self):
            return 0, 0

    loop = FakeLoop()
    gateway._scheduled_outbox = Outbox()
    gateway._vitals.start(loop)
    loop.fire(late=0.6)

    assert gateway.health()["pressure"]["event_loop_lag_p99_ms"] == pytest.approx(600)
    assert gateway.metrics_snapshot()["gauges"]["event_loop_lag_ms"] == pytest.approx(600)

    loop.fire()  # recovered: no longer under pressure, but the stall stays visible
    health = gateway.health()
    assert health["pressure"]["event_loop_lag_p99_ms"] == pytest.approx(0)
    assert health["event_loop"]["delay_ms"] == pytest.approx(600)

    gateway._watchdog = SimpleNamespace(last_lag_ms=5.0)
    assert gateway._compute_pressure().event_loop_lag_p99_ms == 5.0


async def test_a_serving_gateway_reports_vitals_without_a_watchdog(gateway, monkeypatch):
    monkeypatch.setattr(vitals, "INTERVAL", 0.05)
    serving, shutdown = asyncio.Event(), asyncio.Event()

    async def serve(server):
        serving.set()
        await shutdown.wait()

    async def measured():
        while gateway._vitals.loop_delay() is None:
            await asyncio.sleep(0.01)

    with patch("uvicorn.Server.serve", serve):
        task = asyncio.create_task(gateway._start_locked())
        try:
            await asyncio.wait_for(serving.wait(), 5)
            await asyncio.wait_for(measured(), 5)
            assert gateway._watchdog is None
            transport = httpx.ASGITransport(app=gateway._server.config.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
                assert set((await client.get("/health")).json()) == {"status"}
                client.headers["Authorization"] = "Bearer fixture"
                health = (await client.get("/health")).json()
                metrics = (await client.get("/metrics")).text
            assert health["event_loop"]["delay_ms"] >= 0 and health["cpu"]["ratio"] >= 0
            assert f"# TYPE {DELAY} gauge" in metrics and f"# TYPE {CPU} gauge" in metrics
        finally:
            shutdown.set()
            await task
            await gateway.stop()
    assert gateway._vitals._timer is None


def test_recent_delays_keeps_last_three_measured(cpu):
    loop, sampler = FakeLoop(), RuntimeVitals()
    sampler.start(loop)
    assert sampler.recent_delays() == ()
    for late in (0.6, 0.01, 0.61, 0.62):
        loop.fire(late=late)
    assert sampler.recent_delays() == pytest.approx((0.01, 0.61, 0.62))
    sampler.stop()
    assert sampler.recent_delays() == ()
