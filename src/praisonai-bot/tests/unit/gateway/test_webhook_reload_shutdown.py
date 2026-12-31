"""Regression tests for VER-04: reloading while a webhook turn is in flight
must not keep channels down until the HTTP request finishes.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from unittest.mock import AsyncMock

import aiohttp
import pytest

from praisonai_bot.bots.linear import LinearBot
from praisonai_bot.bots.webhook import WebhookBot
from praisonai_bot.bots.whatsapp import WhatsAppBot
from praisonai_bot.gateway.server import WebSocketGateway


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _BlockingAgent:
    name = "slow"

    def __init__(self) -> None:
        self.chat_history: list = []
        self.started = threading.Event()
        self.release = threading.Event()

    def chat(self, prompt: str, **kwargs) -> str:
        self.started.set()
        self.release.wait(30)
        return "done"


class _HealthyChannel:
    platform = "healthy"

    def __init__(self) -> None:
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


@pytest.mark.asyncio
@pytest.mark.parametrize("drain_timeout", [0.2, None])
async def test_webhook_in_flight_turn_does_not_block_reload_restart(
    monkeypatch, tmp_path, drain_timeout
):
    """A reload that cuts an in-flight standalone WebhookBot turn must bound
    shutdown and bring channels back up promptly instead of blocking until the
    webhook turn finishes (or aiohttp's 60s default shutdown timeout).
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    port = _free_port()
    agent = _BlockingAgent()
    bot = WebhookBot(agent=agent, path="/hooks/test", webhook_port=port)
    await bot.start()

    other = _HealthyChannel()
    gateway = WebSocketGateway()
    gateway._channel_bots = {"hook": bot, "other": other}
    gateway._channel_tasks = {}

    async def _send_webhook() -> tuple[int, str]:
        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"http://127.0.0.1:{port}/hooks/test",
                data=json.dumps({"event": "deploy"}).encode(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                return resp.status, await resp.text()

    req_task = asyncio.create_task(_send_webhook())
    try:
        assert await asyncio.to_thread(agent.started.wait, 5), "webhook turn never started"

        t0 = time.monotonic()
        # Reload teardown must complete well under 3s even though agent.release
        # has NOT been set yet.
        await asyncio.wait_for(
            gateway.stop_channels(drain_timeout=drain_timeout), timeout=3.0
        )
        elapsed = time.monotonic() - t0
        assert elapsed < 3.0
        assert other.stopped is True
        assert bot.is_running is False
        assert gateway._channel_bots == {}

        # A replacement WebhookBot on the same port can bind immediately —
        # proving no leaked socket holds the port.
        replacement = WebhookBot(agent=agent, path="/hooks/test", webhook_port=port)
        try:
            await asyncio.wait_for(replacement.start(), timeout=2.0)
            assert replacement.is_running is True
        finally:
            await replacement.stop()

        # The cut HTTP request returned a retryable 5xx (or closed cleanly)
        # promptly rather than hanging.
        try:
            status, _ = await asyncio.wait_for(req_task, timeout=2.0)
            assert status >= 500
        except aiohttp.ClientError:
            pass
    finally:
        agent.release.set()
        if not req_task.done():
            req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        await bot.stop()


@pytest.mark.asyncio
async def test_webhook_turn_finishing_within_drain_succeeds_cleanly(
    monkeypatch, tmp_path
):
    """A normal webhook turn that finishes inside the drain window still returns
    HTTP 200 OK and leaves zero leaked tasks or sockets.
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    port = _free_port()
    agent = _BlockingAgent()
    bot = WebhookBot(agent=agent, path="/hooks/ok", webhook_port=port)
    await bot.start()

    gateway = WebSocketGateway()
    gateway._channel_bots = {"hook": bot}
    gateway._channel_tasks = {}

    async def _send_webhook() -> tuple[int, str]:
        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"http://127.0.0.1:{port}/hooks/ok",
                data=json.dumps({"event": "ping"}).encode(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                return resp.status, await resp.text()

    req_task = asyncio.create_task(_send_webhook())
    try:
        assert await asyncio.to_thread(agent.started.wait, 5)
        stop_task = asyncio.create_task(gateway.stop_channels(drain_timeout=3.0))
        await asyncio.sleep(0.15)
        # Still draining while the turn is running within budget.
        assert not stop_task.done()
        agent.release.set()
        await asyncio.wait_for(stop_task, timeout=3.0)
        status, body = await asyncio.wait_for(req_task, timeout=2.0)
        assert status == 200 and body == "OK"
    finally:
        agent.release.set()
        if not req_task.done():
            req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        await bot.stop()


@pytest.mark.asyncio
async def test_shared_listener_webhook_turn_cut_on_drain_timeout(
    monkeypatch, tmp_path
):
    """Shared-listener WebhookBot also cancels in-flight turns when drain times
    out and returns a retryable 503.
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    started = asyncio.Event()
    never = asyncio.Event()

    async def _stuck_chat(*args, **kwargs):
        started.set()
        await never.wait()
        return "unreachable"

    bot = WebhookBot(agent=object(), path="/hooks/shared")
    bot.mark_shared_mounted()
    bot._session_mgr = AsyncMock()
    bot._session_mgr.chat.side_effect = _stuck_chat
    await bot.start()

    req_task = asyncio.create_task(
        bot.handle_shared_request(raw_body=b'{"x":1}', headers={})
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2.0)
        abandoned = await asyncio.wait_for(bot.drain(0.15), timeout=2.0)
        assert abandoned >= 1
        status, _ = await asyncio.wait_for(req_task, timeout=2.0)
        assert status == 503
    finally:
        never.set()
        if not req_task.done():
            req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        await bot.stop()


@pytest.mark.asyncio
async def test_linear_bot_stop_cancels_in_flight_background_tasks(
    monkeypatch, tmp_path
):
    """LinearBot.stop() must cancel stuck background webhook turns instead of
    awaiting asyncio.gather(*_background_tasks) forever.
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    port = _free_port()
    bot = LinearBot(token="lin_test_token", webhook_port=port)
    bot._fetch_bot_user = AsyncMock()
    await bot.start()

    never = asyncio.Event()
    stuck_task = asyncio.create_task(never.wait())
    bot._background_tasks.add(stuck_task)
    stuck_task.add_done_callback(bot._background_tasks.discard)

    try:
        await asyncio.wait_for(bot.stop(), timeout=2.0)
        assert bot.is_running is False
        assert stuck_task.cancelled()
        assert not bot._background_tasks
    finally:
        never.set()
        if not stuck_task.done():
            stuck_task.cancel()
        await asyncio.gather(stuck_task, return_exceptions=True)
        await bot.stop()


@pytest.mark.asyncio
async def test_whatsapp_bot_stop_cancels_tasks_and_bounds_cleanup(
    monkeypatch, tmp_path
):
    """WhatsAppBot.drain() + stop() must cancel stuck background tasks and
    tear down the aiohttp runner with a bounded timeout (and be idempotent).
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    port = _free_port()
    bot = WhatsAppBot(
        token="wa_token",
        phone_number_id="12345",
        verify_token="vt",
        webhook_port=port,
    )
    run_task = asyncio.create_task(bot.start())
    try:
        for _ in range(50):
            if bot.is_running and bot._site is not None:
                break
            await asyncio.sleep(0.05)
        assert bot.is_running and bot._site is not None

        never = asyncio.Event()
        stuck_task = asyncio.create_task(never.wait())
        bot._background_tasks.add(stuck_task)
        stuck_task.add_done_callback(bot._background_tasks.discard)

        abandoned = await asyncio.wait_for(bot.drain(0.15), timeout=2.0)
        assert abandoned >= 1
        assert stuck_task.cancelled()

        run_task.cancel()
        await asyncio.wait_for(
            asyncio.gather(run_task, return_exceptions=True), timeout=2.0
        )
        # Second stop() call (as gateway does after cancelling the channel task)
        # must be an idempotent no-op, not raise on an unregistered site.
        await asyncio.wait_for(bot.stop(), timeout=2.0)
        assert bot.is_running is False
    finally:
        run_task.cancel()
        await asyncio.gather(run_task, return_exceptions=True)
        await bot.stop()


@pytest.mark.asyncio
async def test_gateway_stop_and_restart_bound_a_hanging_bot_stop(monkeypatch):
    """One channel whose bot.stop() hangs must not keep other channels down
    during stop_channels() or _restart_channel().
    """
    from praisonai_bot.gateway import server as S

    monkeypatch.setattr(S, "_BOT_STOP_TIMEOUT", 0.2, raising=False)

    never = asyncio.Event()

    class _HangingBot:
        async def stop(self) -> None:
            await never.wait()

    other = _HealthyChannel()
    gateway = WebSocketGateway()
    gateway._channel_bots = {"stuck": _HangingBot(), "healthy": other}
    gateway._channel_tasks = {}

    try:
        t0 = time.monotonic()
        await asyncio.wait_for(gateway.stop_channels(), timeout=2.0)
        assert time.monotonic() - t0 < 1.5
        assert other.stopped is True
        assert gateway._channel_bots == {}

        # Same bound for single-channel _restart_channel
        gateway._channel_bots = {"stuck": _HangingBot()}
        t1 = time.monotonic()
        await asyncio.wait_for(gateway._restart_channel("stuck", {}), timeout=2.0)
        assert time.monotonic() - t1 < 1.5
        assert "stuck" not in gateway._channel_bots
    finally:
        never.set()


@pytest.mark.asyncio
async def test_reload_config_cutting_webhook_turn_restarts_channels_promptly(
    monkeypatch, tmp_path
):
    """End-to-end _reload_config_locked: cutting an in-flight webhook turn
    must stop the old channel, release its port, and invoke start_channels()
    promptly rather than leaving all channels down until the turn ends.
    """
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    port = _free_port()
    agent = _BlockingAgent()
    old_bot = WebhookBot(agent=agent, path="/hooks/reload", webhook_port=port)
    await old_bot.start()

    other = _HealthyChannel()
    gateway = WebSocketGateway()
    gateway._reload_drain_timeout = 0.2
    gateway._channel_bots = {"hook": old_bot, "other": other}
    gateway._channel_tasks = {}

    base_cfg = {
        "agents": {"a": {"instructions": "hi"}},
        "channels": {
            "hook": {"platform": "webhook", "path": "/hooks/reload", "webhook_port": port}
        },
        "routing": {"default": "a"},
    }
    new_cfg = {
        **base_cfg,
        "routing": {"default": "a", "dm": "a"},  # triggers full_restart
    }
    gateway._loaded_config = base_cfg

    from types import SimpleNamespace

    monkeypatch.setattr(gateway, "load_gateway_config", lambda _p: new_cfg)
    monkeypatch.setattr(
        gateway,
        "_validate_candidate",
        lambda _cfg: SimpleNamespace(ok=True, candidate={"a": agent}, failures=[]),
    )
    monkeypatch.setattr(gateway, "_activate_candidate", lambda _cand: None)
    monkeypatch.setattr(gateway, "_rate_policy_from_config", lambda _cfg: None)
    monkeypatch.setattr(gateway, "_apply_rate_policy", lambda _p: None)

    restarted_bots: list[WebhookBot] = []

    async def _fake_start_channels(channels_cfg):
        fresh = WebhookBot(agent=agent, path="/hooks/reload", webhook_port=port)
        await fresh.start()
        restarted_bots.append(fresh)
        gateway._channel_bots["hook"] = fresh
        gateway._channel_bots["other"] = _HealthyChannel()

    monkeypatch.setattr(gateway, "start_channels", _fake_start_channels)

    async def _send_webhook() -> tuple[int, str]:
        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"http://127.0.0.1:{port}/hooks/reload",
                data=json.dumps({"event": "push"}).encode(),
                headers={"Content-Type": "application/json"},
            ) as resp:
                return resp.status, await resp.text()

    req_task = asyncio.create_task(_send_webhook())
    try:
        assert await asyncio.to_thread(agent.started.wait, 5)
        t0 = time.monotonic()
        await asyncio.wait_for(
            gateway._reload_config_locked(str(tmp_path / "gateway.yaml")),
            timeout=3.0,
        )
        assert time.monotonic() - t0 < 3.0
        # Channels are back up on the same port while the cut turn is still blocked.
        assert len(restarted_bots) == 1
        assert restarted_bots[0].is_running is True
        assert set(gateway._channel_bots) == {"hook", "other"}
        assert other.stopped is True
        assert gateway._reload_status.last_result == "ok"
    finally:
        agent.release.set()
        if not req_task.done():
            req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        await old_bot.stop()
        for b in restarted_bots:
            await b.stop()
