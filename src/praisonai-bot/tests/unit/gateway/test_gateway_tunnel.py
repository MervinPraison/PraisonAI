"""Gateway public tunnel via cloudflared/ngrok (#8519)."""

import asyncio
import shutil

import pytest

from praisonai_bot.gateway.auth import GatewayStartupError
from praisonai_bot.gateway import tunnel as tunnel_module
from praisonai_bot.gateway.tunnel import GatewayTunnel


class _FakeStdout:
    def __init__(self, lines):
        self._lines = list(lines)

    async def readline(self):
        if self._lines:
            return self._lines.pop(0)
        await asyncio.sleep(3600)
        return b""


class _FakeProcess:
    def __init__(self, lines):
        self.stdout = _FakeStdout(lines)
        self.returncode = None
        self.terminated = False
        self.killed = False

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    async def wait(self):
        return self.returncode


def _install_fake(monkeypatch, lines):
    process = _FakeProcess(lines)
    calls = {}

    async def fake_exec(*argv, **kwargs):
        calls["argv"] = argv
        calls["kwargs"] = kwargs
        return process

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    return process, calls


@pytest.mark.asyncio
async def test_cloudflared_address_found_and_api_ignored(monkeypatch):
    _, calls = _install_fake(
        monkeypatch,
        [
            b"INF api.trycloudflare.com endpoint https://api.trycloudflare.com\n",
            b"INF |  https://brave-river-1234.trycloudflare.com  |\n",
        ],
    )
    tunnel = GatewayTunnel("cloudflared", 8765)
    assert await tunnel.start() == "https://brave-river-1234.trycloudflare.com"
    assert calls["argv"][1:] == (
        "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8765",
    )
    await tunnel.close()


@pytest.mark.asyncio
async def test_ngrok_address_found(monkeypatch):
    _, calls = _install_fake(
        monkeypatch,
        [b't=2026 lvl=info msg="started tunnel" url=https://abc.ngrok-free.app\n'],
    )
    tunnel = GatewayTunnel("ngrok", 9000)
    assert await tunnel.start() == "https://abc.ngrok-free.app"
    assert calls["argv"][1:] == (
        "http", "http://127.0.0.1:9000",
        "--log", "stdout", "--log-format", "logfmt",
    )
    await tunnel.close()


@pytest.mark.asyncio
async def test_missing_program_names_it(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(GatewayStartupError, match="cloudflared"):
        await GatewayTunnel("cloudflared", 8765).start()


@pytest.mark.asyncio
async def test_timeout_stops_process(monkeypatch):
    process, _ = _install_fake(monkeypatch, [b"still starting\n"])
    with pytest.raises(GatewayStartupError, match="did not print"):
        await GatewayTunnel("ngrok", 8765).start(timeout=0.05)
    assert process.terminated


@pytest.mark.asyncio
async def test_close_twice_is_safe(monkeypatch):
    process, _ = _install_fake(
        monkeypatch, [b"https://calm-lake-42.trycloudflare.com\n"]
    )
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    await tunnel.close()
    await tunnel.close()
    assert process.terminated


def test_unknown_provider_refused():
    with pytest.raises(GatewayStartupError, match="Unknown tunnel provider"):
        GatewayTunnel("tailscale", 8765)


@pytest.mark.asyncio
async def test_weak_token_refused_before_binding(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    config = GatewayConfig(host="127.0.0.1", port=8765, auth_token="change-me")
    gateway = WebSocketGateway(config=config)
    gateway._tunnel_provider = "cloudflared"
    with pytest.raises(GatewayStartupError):
        await gateway._start_locked()


def test_tunnel_schema_accepts_providers_and_rejects_others():
    from pydantic import ValidationError

    from praisonai_bot.bots._config_schema import GatewayServerSchema

    assert GatewayServerSchema(tunnel="ngrok").tunnel == "ngrok"
    assert GatewayServerSchema().tunnel is None
    with pytest.raises(ValidationError):
        GatewayServerSchema(tunnel="tailscale")


def test_reload_weak_token_refused_with_tunnel_on_loopback():
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    config = GatewayConfig(
        host="127.0.0.1", port=8765, auth_token="a-strong-token-0123456789"
    )
    gateway = WebSocketGateway(config=config)
    gateway._tunnel_provider = "cloudflared"
    with pytest.raises(ValueError):
        gateway._check_reloaded_auth_token({"auth_token": "change-me"})
    # Without a tunnel, loopback reload keeps the permissive rule.
    gateway._tunnel_provider = None
    gateway._check_reloaded_auth_token({"auth_token": "change-me"})


@pytest.mark.asyncio
async def test_tunnel_opens_only_after_listener_started(monkeypatch):
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    opened = []

    class _FakeTunnel:
        def __init__(self, provider, port, host="127.0.0.1"):
            opened.append((provider, port, host))

        async def start(self):
            return "https://example.trycloudflare.com"

        async def close(self):
            pass

    monkeypatch.setattr(tunnel_module, "GatewayTunnel", _FakeTunnel)
    config = GatewayConfig(
        host="127.0.0.1", port=8765, auth_token="a-strong-token-0123456789"
    )
    gateway = WebSocketGateway(config=config)
    gateway._tunnel_provider = "cloudflared"

    class _Server:
        started = False

    gateway._server = _Server()
    task = asyncio.create_task(gateway._open_tunnel_when_listening())
    await asyncio.sleep(0.25)
    assert opened == []  # listener not up yet: no tunnel, no public URL
    gateway._server.started = True
    await asyncio.wait_for(task, timeout=5)
    assert opened == [("cloudflared", gateway._port, "127.0.0.1")]
    assert "https://example.trycloudflare.com" in gateway.config.allowed_origins


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "host,expected",
    [("127.0.0.2", "http://127.0.0.2:8765"), ("::1", "http://[::1]:8765")],
)
async def test_tunnel_forwards_to_bound_loopback(monkeypatch, host, expected):
    _, calls = _install_fake(
        monkeypatch, [b"https://calm-lake-42.trycloudflare.com\n"]
    )
    tunnel = GatewayTunnel("cloudflared", 8765, host=host)
    await tunnel.start()
    assert expected in calls["argv"]
    await tunnel.close()


@pytest.mark.asyncio
async def test_close_keeps_draining_until_process_exits(monkeypatch):
    process, _ = _install_fake(
        monkeypatch, [b"https://calm-lake-42.trycloudflare.com\n"]
    )
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    drain_task = tunnel._drain_task
    assert drain_task is not None
    seen = {}

    async def wait():
        seen["drain_done_during_wait"] = drain_task.done()
        return process.returncode

    process.wait = wait
    await tunnel.close()
    # Drain was still running while waiting for the process to exit,
    # and is cleaned up afterwards.
    assert seen["drain_done_during_wait"] is False
    assert tunnel._drain_task is None


@pytest.mark.asyncio
async def test_failed_start_closes_spawned_process(monkeypatch):
    process, _ = _install_fake(monkeypatch, [b"boom\n", b""])
    with pytest.raises(GatewayStartupError, match="exited before"):
        await GatewayTunnel("ngrok", 8765).start()
    assert process.terminated


def test_cli_rejects_invalid_tunnel_before_saving_flags(monkeypatch):
    from praisonaiagents.gateway import GATEWAY_FATAL_CONFIG_EXIT_CODE

    from praisonai_bot.cli.features import gateway as gateway_feature

    saved = []
    monkeypatch.setattr(
        gateway_feature, "_persist_start_flags",
        lambda *a, **k: saved.append(a),
    )
    handler = gateway_feature.GatewayHandler()
    for bad in ("", "tailscale"):
        assert handler.start(tunnel=bad) == GATEWAY_FATAL_CONFIG_EXIT_CODE
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert (
        handler.start(tunnel="ngrok")
        == GATEWAY_FATAL_CONFIG_EXIT_CODE
    )
    assert saved == []


@pytest.mark.asyncio
async def test_close_during_pending_spawn_stops_child(monkeypatch):
    """Shutdown while subprocess creation is pending must not lose the child."""
    process = _FakeProcess([b"https://calm-lake-42.trycloudflare.com\n"])
    spawn_gate = asyncio.Event()

    async def fake_exec(*argv, **kwargs):
        await spawn_gate.wait()
        return process

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    tunnel = GatewayTunnel("cloudflared", 8765)
    start_task = asyncio.create_task(tunnel.start())
    await asyncio.sleep(0.05)  # spawn pending, _process not yet assigned
    close_task = asyncio.create_task(tunnel.close())
    await asyncio.sleep(0.05)
    spawn_gate.set()  # child creation finishes after shutdown began
    await asyncio.wait_for(close_task, timeout=5)
    with pytest.raises(asyncio.CancelledError):
        await start_task
    assert process.terminated
    assert tunnel._process is None


@pytest.mark.asyncio
async def test_cancelled_close_still_terminates_and_keeps_ownership(monkeypatch):
    """Cancelling close() mid-wait must not release a live child."""
    process, _ = _install_fake(
        monkeypatch, [b"https://calm-lake-42.trycloudflare.com\n"]
    )
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    wait_gate = asyncio.Event()

    async def blocking_wait():
        await wait_gate.wait()
        return process.returncode

    process.wait = blocking_wait
    close_task = asyncio.create_task(tunnel.close())
    await asyncio.sleep(0.05)
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    # Termination is still in flight; ownership retained, drain alive.
    assert tunnel._process is process
    wait_gate.set()
    await asyncio.wait_for(tunnel.close(), timeout=5)  # joins same close
    assert process.terminated
    assert tunnel._process is None
    assert tunnel._drain_task is None


@pytest.mark.asyncio
async def test_cancelled_start_terminates_spawned_process(monkeypatch):
    process, _ = _install_fake(monkeypatch, [b"still starting\n"])
    tunnel = GatewayTunnel("ngrok", 8765)
    start_task = asyncio.create_task(tunnel.start())
    await asyncio.sleep(0.05)
    start_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start_task
    assert process.terminated
    assert tunnel._process is None


@pytest.mark.asyncio
async def test_close_during_startup_with_caller_cleanup_does_not_hang(monkeypatch):
    """Shutdown during startup must not deadlock on the caller's cleanup.

    Mirrors ``_open_tunnel_when_listening``: the task that ran ``start()``
    calls ``close()`` again from its cancellation handler, while the
    shutdown ``close()`` is already waiting for that task to finish.
    """
    process, _ = _install_fake(monkeypatch, [b"still starting\n"])
    tunnel = GatewayTunnel("ngrok", 8765)

    async def open_tunnel():
        try:
            await tunnel.start()
        except asyncio.CancelledError:
            await tunnel.close()
            raise

    open_task = asyncio.create_task(open_tunnel())
    await asyncio.sleep(0.05)  # spawned, still waiting for the address
    close_task = asyncio.create_task(tunnel.close())
    try:
        # Timeout guard: a regression fails here instead of hanging.
        await asyncio.wait_for(close_task, timeout=5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(open_task, timeout=5)
    finally:
        open_task.cancel()
        close_task.cancel()
        await asyncio.gather(open_task, close_task, return_exceptions=True)
    assert process.terminated
    assert tunnel._process is None


@pytest.mark.parametrize(
    "provider, expected",
    [
        # Tunnel hop is trusted for attribution: bucket on the real
        # client the tunnel appended, never the spoofed prefix.
        ("cloudflared", ["203.0.113.9", "198.51.100.7", "127.0.0.1"]),
        # No tunnel: forwarding headers stay untrusted, bucket on peer.
        (None, ["127.0.0.1", "127.0.0.1"]),
    ],
)
def test_tunnel_clients_get_own_preauth_buckets(
    monkeypatch, tmp_path, provider, expected
):
    """Tunnel clients must not share one pre-auth budget (and vice versa)."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    seen = []

    class _Budget:
        def __init__(self, *a, **kw):
            pass

        def acquire(self, ip):
            seen.append(ip)
            return False  # exhausted -> rejected before auth

        def release(self, ip):
            pass

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(
        "praisonai_bot.gateway.rate_limiter.PreauthConnectionBudget", _Budget
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.check_port_available",
        lambda *a: (True, None),
    )
    lock = SimpleNamespace(
        acquire_lock=Mock(return_value=True), release_lock=Mock()
    )
    monkeypatch.setattr(
        "praisonai_bot.gateway.port_utils.GatewayPIDLock", lambda **kw: lock
    )
    server = SimpleNamespace(serve=AsyncMock(), should_exit=False)

    def capture_server(cfg):
        cfg.load()
        server.app = cfg.loaded_app
        return server

    monkeypatch.setattr("uvicorn.Server", capture_server)
    gateway = WebSocketGateway(
        config=GatewayConfig(
            host="127.0.0.1", port=8765,
            auth_token="a-strong-token-0123456789",
        )
    )
    asyncio.run(gateway.start())
    gateway._tunnel_provider = provider
    if provider is None:
        gateway._host = "0.0.0.0"  # external bind: budget applies, peer-keyed
    gateway._loaded_config = {"gateway": {}}  # no trusted_proxies configured

    async def connect(forwarded_for):
        scope = {
            "type": "websocket", "path": "/ws", "raw_path": b"/ws",
            "query_string": b"", "scheme": "ws",
            "server": ("gateway", 80), "client": ("127.0.0.1", 5555),
            "headers": [(b"host", b"gateway")] + (
                [(b"x-forwarded-for", forwarded_for.encode())]
                if forwarded_for else []
            ),
            "subprotocols": [], "asgi": {"version": "3.0"},
        }
        inbox = [{"type": "websocket.connect"}]

        async def receive():
            if inbox:
                return inbox.pop(0)
            await asyncio.sleep(0.01)
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(message):
            pass

        await asyncio.wait_for(server.app(scope, receive, send), 5)

    async def scenario():
        # Spoofed prefix + real client appended by the tunnel hop.
        await connect("192.0.2.1, 203.0.113.9")
        await connect("198.51.100.7")
        # No forwarding headers: with a tunnel up there is no loopback
        # exemption (bucketed on the peer); without one, direct local
        # stays exempt and never reaches the budget.
        await connect(None)

    asyncio.run(scenario())
    assert seen == expected


@pytest.mark.asyncio
async def test_await_settled_returns_completed_result_despite_cancellation():
    """A second cancellation must not lose a completed spawn's handle."""
    gate = asyncio.Event()

    async def spawn():
        await gate.wait()
        return "process-handle"

    child = asyncio.create_task(spawn())
    waiter = asyncio.create_task(tunnel_module._await_settled(child))
    await asyncio.sleep(0.05)
    gate.set()  # child completes first...
    waiter.cancel()  # ...then the shielded waiter is cancelled
    assert await asyncio.wait_for(waiter, timeout=5) == "process-handle"


@pytest.mark.asyncio
async def test_close_during_startup_caller_cleanup_via_task_does_not_hang(
    monkeypatch,
):
    """Shutdown close waits for startup only, not the caller's whole task.

    The opener's cancellation cleanup joins the in-flight close from a
    separate task; if close awaited the opener task itself, each side
    would wait for the other forever.
    """
    process, _ = _install_fake(monkeypatch, [b"still starting\n"])
    tunnel = GatewayTunnel("ngrok", 8765)

    async def open_tunnel():
        try:
            await tunnel.start()
        except asyncio.CancelledError:
            await asyncio.create_task(tunnel.close())
            raise

    open_task = asyncio.create_task(open_tunnel())
    await asyncio.sleep(0.05)  # spawned, still waiting for the address
    close_task = asyncio.create_task(tunnel.close())
    try:
        await asyncio.wait_for(close_task, timeout=5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(open_task, timeout=5)
    finally:
        open_task.cancel()
        close_task.cancel()
        await asyncio.gather(open_task, close_task, return_exceptions=True)
    assert process.terminated
    assert tunnel._process is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "preconfigured,expected_after_close",
    [
        (["https://app.example.com"], ["https://app.example.com"]),
        # Already configured before startup: not tunnel-added, keep it.
        (
            ["https://example.trycloudflare.com"],
            ["https://example.trycloudflare.com"],
        ),
    ],
)
async def test_tunnel_origin_removed_on_close(
    monkeypatch, preconfigured, expected_after_close
):
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    urls = iter(
        [
            "https://example.trycloudflare.com",
            "https://second.trycloudflare.com",
        ]
    )

    class _FakeTunnel:
        def __init__(self, provider, port, host="127.0.0.1"):
            pass

        async def start(self):
            return next(urls)

        async def close(self):
            pass

    monkeypatch.setattr(tunnel_module, "GatewayTunnel", _FakeTunnel)
    config = GatewayConfig(
        host="127.0.0.1", port=8765,
        auth_token="a-strong-token-0123456789",
        allowed_origins=list(preconfigured),
    )
    gateway = WebSocketGateway(config=config)
    gateway._tunnel_provider = "cloudflared"

    class _Server:
        started = True

    gateway._server = _Server()
    await gateway._open_tunnel_when_listening()
    assert "https://example.trycloudflare.com" in gateway.config.allowed_origins
    await gateway._close_tunnel()
    assert gateway.config.allowed_origins == expected_after_close
    # Restarting the same gateway object must not resurrect the old URL.
    await gateway._open_tunnel_when_listening()
    assert gateway.config.allowed_origins == [
        *expected_after_close,
        "https://second.trycloudflare.com",
    ]
    await gateway._close_tunnel()
    assert gateway.config.allowed_origins == expected_after_close


@pytest.mark.asyncio
async def test_tunnel_opener_rejects_startup_once_draining(monkeypatch):
    """Shutdown before listener readiness must not publish a tunnel.

    ``announce_and_shutdown`` flips ``_draining`` before announcing
    drain; the opener must honour it even when no tunnel exists yet
    to close, instead of starting one and printing the public URL
    during shutdown.
    """
    from praisonaiagents.gateway import GatewayConfig

    from praisonai_bot.gateway.server import WebSocketGateway

    constructed = []

    class _FakeTunnel:
        def __init__(self, provider, port, host="127.0.0.1"):
            constructed.append(provider)

        async def start(self):
            return "https://example.trycloudflare.com"

        async def close(self):
            pass

    monkeypatch.setattr(tunnel_module, "GatewayTunnel", _FakeTunnel)
    gateway = WebSocketGateway(
        config=GatewayConfig(host="127.0.0.1", port=8765)
    )
    gateway._tunnel_provider = "cloudflared"

    class _Server:
        started = True

    gateway._server = _Server()
    gateway._draining = True  # shutdown began before the opener ran
    await gateway._open_tunnel_when_listening()
    assert constructed == []
    assert gateway._tunnel is None
