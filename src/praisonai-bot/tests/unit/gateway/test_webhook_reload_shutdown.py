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


def test_make_app_runner_aiohttp_38_fallback(monkeypatch):
    """make_app_runner() must omit shutdown_timeout on aiohttp 3.8.x where
    BaseRunner.__init__ forwards unknown kwargs to RequestHandler and crashes
    every incoming connection, while passing it on aiohttp 3.9+."""
    from aiohttp import web

    from praisonai_bot.bots._webhook_lifecycle import (
        WEBHOOK_SHUTDOWN_TIMEOUT,
        make_app_runner,
    )

    app = web.Application()

    # Installed aiohttp 3.9+ passes shutdown_timeout through BaseRunner.
    real_runner = make_app_runner(app)
    assert getattr(real_runner, "_shutdown_timeout", None) == WEBHOOK_SHUTDOWN_TIMEOUT

    # Simulate aiohttp 3.8.x: neither BaseRunner nor AppRunner declares shutdown_timeout.
    received_38: list[dict] = []

    class _BaseRunner38:
        def __init__(self, *, handle_signals: bool = False, **kwargs):
            received_38.append(dict(kwargs))

    class _AppRunner38(_BaseRunner38):
        def __init__(self, _app, *, handle_signals: bool = False, **kwargs):
            super().__init__(handle_signals=handle_signals, **kwargs)

    monkeypatch.setattr(web, "AppRunner", _AppRunner38)
    make_app_runner(app)
    assert received_38 == [{}]

    # Simulate aiohttp 3.9+: BaseRunner declares shutdown_timeout.
    received_39: list[float] = []

    class _BaseRunner39:
        def __init__(
            self,
            *,
            handle_signals: bool = False,
            shutdown_timeout: float = 60.0,
            **kwargs,
        ):
            received_39.append(shutdown_timeout)

    class _AppRunner39(_BaseRunner39):
        def __init__(self, _app, *, handle_signals: bool = False, **kwargs):
            super().__init__(handle_signals=handle_signals, **kwargs)

    monkeypatch.setattr(web, "AppRunner", _AppRunner39)
    make_app_runner(app, shutdown_timeout=1.5)
    assert received_39 == [1.5]


@pytest.mark.asyncio
async def test_agentmail_stop_bounds_cleanup_and_cancels_tasks(monkeypatch):
    """AgentMailBot.stop() must bound slow runner.cleanup() and always cancel
    in-flight _background_tasks even when cleanup times out or fails (and a
    retry stop() must not be a no-op if cleanup was interrupted)."""
    from praisonai_bot.bots import _webhook_lifecycle as wl
    from praisonai_bot.bots.agentmail import AgentMailBot

    monkeypatch.setattr(wl, "WEBHOOK_SHUTDOWN_TIMEOUT", 0.1)

    never = asyncio.Event()
    site_stopped = []

    class _FakeSite:
        async def stop(self) -> None:
            site_stopped.append(True)

    class _HangingRunner:
        async def cleanup(self) -> None:
            await never.wait()

    bot = AgentMailBot(token="t", inbox_id="a@agentmail.to", mode="webhook")
    bot._is_running = True
    bot._webhook_site = _FakeSite()
    bot._webhook_runner = _HangingRunner()

    bg_cancelled = []

    async def _stuck_bg() -> None:
        try:
            await never.wait()
        except asyncio.CancelledError:
            bg_cancelled.append(True)
            raise

    bg_task = asyncio.create_task(_stuck_bg())
    bot._background_tasks.add(bg_task)
    bg_task.add_done_callback(bot._background_tasks.discard)
    await asyncio.sleep(0)

    # Patch stop_aiohttp_server's default cleanup_timeout via wrapper so test is fast.
    orig_stop = wl.stop_aiohttp_server

    async def _fast_stop(site, runner, *, tasks=None):
        return await orig_stop(site, runner, tasks=tasks, cleanup_timeout=0.15)

    monkeypatch.setattr(
        "praisonai_bot.bots.agentmail.stop_aiohttp_server", _fast_stop
    )

    try:
        t0 = time.monotonic()
        await asyncio.wait_for(bot.stop(), timeout=2.0)
        assert time.monotonic() - t0 < 1.5
        assert site_stopped == [True]
        assert bg_cancelled == [True]
        assert not bot._background_tasks
        assert bot._is_running is False
        assert bot._webhook_site is None
        assert bot._webhook_runner is None
    finally:
        never.set()
        if not bg_task.done():
            bg_task.cancel()
        await asyncio.gather(bg_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_agentmail_stop_finally_cancels_tasks_when_stop_is_cancelled(monkeypatch):
    """If an outer timeout cancels AgentMailBot.stop() during site.stop(),
    the finally block still cancels _background_tasks and a retry stop() cleans
    up the remaining webhook site/runner instead of returning early."""
    from praisonai_bot.bots.agentmail import AgentMailBot

    never = asyncio.Event()
    site_calls = 0
    runner_cleaned = []

    class _FlakySite:
        async def stop(self) -> None:
            nonlocal site_calls
            site_calls += 1
            if site_calls == 1:
                await never.wait()

    class _FakeRunner:
        async def cleanup(self) -> None:
            runner_cleaned.append(True)

    bot = AgentMailBot(token="t", inbox_id="a@agentmail.to", mode="webhook")
    bot._is_running = True
    bot._webhook_site = _FlakySite()
    bot._webhook_runner = _FakeRunner()

    bg_task = asyncio.create_task(never.wait())
    bot._background_tasks.add(bg_task)
    bg_task.add_done_callback(bot._background_tasks.discard)
    await asyncio.sleep(0)

    try:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(bot.stop(), timeout=0.1)

        # Even though stop() timed out, finally cancelled _background_tasks.
        assert bg_task.cancelled()
        assert bot._is_running is False
        # Site/runner were not cleared prematurely, so retry stop() finishes cleanup.
        await asyncio.wait_for(bot.stop(), timeout=2.0)
        assert site_calls == 2
        assert runner_cleaned == [True]
        assert bot._webhook_site is None
        assert bot._webhook_runner is None
    finally:
        never.set()
        if not bg_task.done():
            bg_task.cancel()
        await asyncio.gather(bg_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_whatsapp_stop_marks_cleanup_only_after_completion_and_tracks_web_send():
    """WhatsAppBot must only mark _stopped_site/_cleaned_runner after
    stop_aiohttp_server finishes, and _web_send() must count in session.sending()
    so drain() waits for in-flight Web-mode sends."""
    never = asyncio.Event()
    site_calls = 0
    runner_cleaned = []

    class _FlakySite:
        async def stop(self) -> None:
            nonlocal site_calls
            site_calls += 1
            if site_calls == 1:
                await never.wait()

    class _FakeRunner:
        async def cleanup(self) -> None:
            runner_cleaned.append(True)

    bot = WhatsAppBot(token="wa_token", phone_number_id="12345", verify_token="vt")
    bot._site = _FlakySite()
    bot._runner = _FakeRunner()

    # First stop() cancelled while site.stop() is blocked -> must not mark done.
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(bot.stop(), timeout=0.1)
    assert getattr(bot, "_stopped_site", None) is None
    assert getattr(bot, "_cleaned_runner", None) is None

    # Retry stop() runs site.stop() and runner.cleanup() and marks them done.
    await asyncio.wait_for(bot.stop(), timeout=2.0)
    assert site_calls == 2
    assert runner_cleaned == [True]
    assert bot._stopped_site is bot._site
    assert bot._cleaned_runner is bot._runner

    # Web-mode _web_send() is counted by session.sending() so drain() waits for it.
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _FakeWebAdapter:
        is_connected = True

        async def send_message(self, to, text):
            send_started.set()
            await release_send.wait()

    bot._web_adapter = _FakeWebAdapter()
    send_task = asyncio.create_task(bot._web_send("123@s.whatsapp.net", "hello"))
    try:
        await asyncio.wait_for(send_started.wait(), timeout=2.0)
        assert bot._session_mgr.running_turns() >= 1
        drain_task = asyncio.create_task(bot.drain(2.0))
        await asyncio.sleep(0.15)
        assert not drain_task.done()
        release_send.set()
        abandoned = await asyncio.wait_for(drain_task, timeout=2.0)
        assert abandoned == 0
        await asyncio.wait_for(send_task, timeout=2.0)
    finally:
        never.set()
        release_send.set()
        if not send_task.done():
            send_task.cancel()
        await asyncio.gather(send_task, return_exceptions=True)


@pytest.mark.asyncio
async def test_webhook_cancelled_after_tool_started_completes_journal_and_returns_200(
    monkeypatch, tmp_path
):
    """When a webhook turn is cancelled mid-flight AFTER a tool started,
    _session.py must complete the ingress journal entry (instead of disown())
    and WebhookBot must return 200 (not 503) so the sender does not retry and
    duplicate side effects."""
    import sqlite3

    from praisonaiagents.agent.chat_mixin import _turn_counters

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_INSECURE_WEBHOOKS", "true")

    started = threading.Event()
    release = threading.Event()

    class _ToolStartingAgent:
        name = "side_effect_agent"

        def __init__(self) -> None:
            self.chat_history: list = []

        def chat(self, prompt: str, **kwargs) -> str:
            for turns in _turn_counters.get():
                turns.append(
                    {
                        "tools": 1,
                        "given": (),
                        "error": None,
                        "timed_out": False,
                        "emptied": False,
                        "answered": False,
                        "notice": None,
                        "agent": self,
                        "outer": None,
                    }
                )
            started.set()
            release.wait(30)
            return "done"

    agent = _ToolStartingAgent()
    bot = WebhookBot(agent=agent, path="/hooks/side-effect")
    bot.mark_shared_mounted()
    await bot.start()

    req_task = asyncio.create_task(
        bot.handle_shared_request(
            raw_body=b'{"action":"charge"}',
            headers={"X-Delivery-Id": "delivery-tool-1"},
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 5), "agent never started tool"
        abandoned = await asyncio.wait_for(bot.drain(0.15), timeout=2.0)
        assert abandoned >= 1
        status, body = await asyncio.wait_for(req_task, timeout=2.0)
        assert status == 200
        assert "not repeated" in body.lower()

        journal = bot._session_mgr._ingress_journal
        assert journal is not None
        with sqlite3.connect(journal.path) as db:
            rows = db.execute(
                "SELECT status FROM ingress_journal WHERE message_id = ?",
                ("delivery-tool-1",),
            ).fetchall()
        assert rows == [("completed",)]
        # A redelivery with the same delivery ID is now deduplicated.
        assert journal.is_handled(
            "webhook", "default", "webhook:/hooks/side-effect", "delivery-tool-1"
        )
    finally:
        release.set()
        if not req_task.done():
            req_task.cancel()
        await asyncio.gather(req_task, return_exceptions=True)
        await bot.stop()
