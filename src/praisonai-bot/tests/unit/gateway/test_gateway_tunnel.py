"""``gateway start --tunnel``: a public address from an installed program (#8519).

``FakeProcess`` stands in for cloudflared and ngrok; one test runs a shell script.
"""

import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest

pytest.importorskip("starlette")
uvicorn = pytest.importorskip("uvicorn")

from praisonai_bot.gateway import tunnel as tunnel_module
from praisonai_bot.gateway.auth import GatewayStartupError
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.gateway.tunnel import GatewayTunnel, assert_tunnel_safe, tunnel_target_host
from praisonaiagents.gateway.config import GatewayConfig, SessionConfig

TOKEN = "tunnel-test-token-0123456789"
CLOUDFLARED = "https://calm-river-12.trycloudflare.com"
NGROK = "https://ab12-203-0-113-9.ngrok-free.app"
CLOUDFLARED_LINES = [
    "INF Requesting new quick Tunnel on trycloudflare.com...",
    f"INF |  {CLOUDFLARED}  |",
]
NGROK_LINES = [
    "t=2026-12-25 lvl=info msg=\"starting web service\" obj=web addr=127.0.0.1:4040",
    f"t=2026-12-25 lvl=info msg=\"started tunnel\" addr=http://127.0.0.1:8765 url={NGROK}",
]


class FakeProcess:
    """A tunnel program that prints ``lines`` and runs until it is stopped."""

    def __init__(self, lines, stubborn=False):
        self.stdout = asyncio.StreamReader()
        self.stdout.feed_data("".join(f"{line}\n" for line in lines).encode())
        self.returncode = None
        self.signals = []  # True for a forced stop
        self._stubborn = stubborn
        self._ended = asyncio.Event()

    def end(self, code):
        if self.returncode is None:
            self.returncode = code
            self.stdout.feed_eof()
            self._ended.set()

    def signal(self, force):
        self.signals.append(force)
        if force or not self._stubborn:
            self.end(-9 if force else -15)

    async def wait(self):
        await self._ended.wait()
        return self.returncode


class Programs:
    """The programs started so far, and what the next one prints."""

    def __init__(self):
        self.lines = CLOUDFLARED_LINES
        self.stubborn = False
        self.exits = False
        self.calls = []
        self.processes = []

    async def start(self, *command, **kwargs):
        process = FakeProcess(self.lines, self.stubborn)
        if self.exits:
            process.end(1)
        self.calls.append((command, kwargs))
        self.processes.append(process)
        return process


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for var in ("PRAISONAI_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(var, str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", TOKEN)
    # Unset, so that a direct local request normally needs no token.
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "")
    monkeypatch.setenv("GATEWAY_ALLOWED_ORIGINS", "")


@pytest.fixture
def programs(monkeypatch):
    programs = Programs()
    monkeypatch.setattr(tunnel_module.shutil, "which", lambda name: f"/opt/{name}")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", programs.start)
    # Never signal a real process group on behalf of a fake one.
    monkeypatch.setattr(
        GatewayTunnel, "_signal", staticmethod(lambda process, force: process.signal(force))
    )
    return programs


def _gateway(**config):
    return WebSocketGateway(config=GatewayConfig(
        **{"auth_token": TOKEN, "session_config": SessionConfig(persist=False), **config}
    ))


async def _start_up_only(server, sockets=None):
    """``uvicorn.Server.serve`` that ends once the gateway has started."""
    await server.startup(sockets=sockets)


@asynccontextmanager
async def _running(provider=None, **config):
    """The real app and start-up, with only the listener replaced."""
    serving, shutdown = asyncio.Event(), asyncio.Event()

    async def serve(server):
        await server.startup()
        serving.set()
        await shutdown.wait()

    gateway = _gateway(**config)
    gateway._tunnel_override = provider
    with patch("uvicorn.Server.serve", serve), patch("uvicorn.Server.startup", AsyncMock()):
        task = asyncio.create_task(gateway._start_locked())
        try:
            await asyncio.wait_for(serving.wait(), 5)
            yield gateway
        finally:
            shutdown.set()
            await task
            await gateway.stop()


async def _get(gateway, path="/info", **headers):
    transport = httpx.ASGITransport(app=gateway._server.config.app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
        return (await client.get(path, headers=headers)).status_code


# --- the program ---------------------------------------------------------


@pytest.mark.parametrize("provider, lines, address, arguments", [
    ("cloudflared", CLOUDFLARED_LINES, CLOUDFLARED,
     ["tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:9000"]),
    ("ngrok", NGROK_LINES, NGROK,
     ["http", "http://127.0.0.1:9000", "--log", "stdout", "--log-format", "logfmt"]),
])
async def test_address_is_found_and_close_ends_the_program(
    programs, monkeypatch, provider, lines, address, arguments
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-not-for-the-tunnel")
    monkeypatch.setenv("NGROK_AUTHTOKEN", "ngrok-own-setting")
    programs.lines = lines
    tunnel = GatewayTunnel(provider, 9000)

    assert await tunnel.start() == address

    (command, kwargs), = programs.calls
    assert list(command) == [f"/opt/{provider}", *arguments]
    assert kwargs["stderr"] == asyncio.subprocess.STDOUT
    assert "GATEWAY_AUTH_TOKEN" not in kwargs["env"]
    assert "OPENAI_API_KEY" not in kwargs["env"]
    assert kwargs["env"]["NGROK_AUTHTOKEN"] == "ngrok-own-setting"

    await tunnel.close()
    await tunnel.close()
    assert programs.processes[0].signals == [False]


async def test_the_api_address_of_cloudflare_is_ignored(programs):
    programs.lines = ["ERR https://api.trycloudflare.com/tunnel is slow", *CLOUDFLARED_LINES]
    tunnel = GatewayTunnel("cloudflared", 8765)
    assert await tunnel.start() == CLOUDFLARED
    await tunnel.close()


async def test_missing_program_is_named(programs, monkeypatch):
    monkeypatch.setattr(tunnel_module.shutil, "which", lambda name: None)
    with pytest.raises(GatewayStartupError, match="cloudflared"):
        await GatewayTunnel("cloudflared", 8765).start()
    assert programs.calls == []


async def test_no_address_in_time_stops_the_program(programs, monkeypatch):
    monkeypatch.setattr(tunnel_module, "START_TIMEOUT", 0.05)
    programs.lines = ["INF still trying"]
    with pytest.raises(GatewayStartupError, match="no public address"):
        await GatewayTunnel("cloudflared", 8765).start()
    assert programs.processes[0].signals == [False]


async def test_program_that_ends_early_is_reported_without_its_output(programs):
    programs.lines, programs.exits = ["ERROR: bad authtoken: ngrok-secret"], True
    with pytest.raises(GatewayStartupError, match="no public address") as error:
        await GatewayTunnel("ngrok", 8765).start()
    assert "ngrok-secret" not in str(error.value)


async def test_cancelled_start_stops_the_program(programs):
    programs.lines = []
    task = asyncio.create_task(GatewayTunnel("cloudflared", 8765).start())
    while not programs.processes:
        await asyncio.sleep(0)
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert programs.processes[0].returncode is not None


async def test_close_kills_a_program_that_does_not_stop(programs, monkeypatch):
    monkeypatch.setattr(tunnel_module, "STOP_TIMEOUT", 0.05)
    programs.stubborn = True
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    await tunnel.close()
    assert programs.processes[0].signals == [False, True]


@pytest.mark.skipif(os.name != "posix", reason="needs a shell and process groups")
async def test_close_ends_what_a_launcher_script_started(tmp_path, monkeypatch, is_gone):
    """The ``ngrok`` on the PATH may be a script that runs the real program."""
    script, child = tmp_path / "cloudflared", tmp_path / "child"
    script.write_text(f'#!/bin/sh\nsleep 60 &\necho $! > "{child}"\necho {CLOUDFLARED} >&2\nwait\n')
    script.chmod(0o755)
    monkeypatch.setattr(tunnel_module.shutil, "which", lambda name: str(script))

    tunnel = GatewayTunnel("cloudflared", 8765)
    assert await tunnel.start() == CLOUDFLARED
    process, pid = tunnel._process, int(child.read_text())
    await tunnel.close()

    assert process.returncode == -signal.SIGTERM
    for _ in range(300):
        if is_gone(pid):
            break
        await asyncio.sleep(0.01)
    assert is_gone(pid)


async def test_output_is_read_after_the_address_and_an_early_end_is_logged(programs, caplog):
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    process = programs.processes[0]
    process.stdout.feed_data(b"x" * 300_000)
    process.end(1)
    await asyncio.wait_for(tunnel._reader, 5)
    assert process.stdout.at_eof()
    assert "no longer works" in caplog.text
    await tunnel.close()
    assert process.signals == []


# --- what is refused before the gateway binds ----------------------------


@pytest.mark.parametrize("config, reason", [
    ({"auth_token": "change-me"}, "weak"),
    ({"auth_token": ""}, "weak"),
    ({"auth_token": "  "}, "weak"),
    ({"ssl_cert": "cert.pem", "ssl_key": "key.pem"}, "ssl_cert"),
    ({"host": "192.168.1.5"}, "192.168.1.5"),
])
def test_unsafe_configuration_is_refused(programs, config, reason):
    with pytest.raises(GatewayStartupError, match=reason):
        assert_tunnel_safe("cloudflared", GatewayConfig(**{"auth_token": TOKEN, **config}))


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.2", "::1", "localhost", "0.0.0.0", "::"])
def test_loopback_and_wildcard_hosts_are_accepted(programs, host):
    assert_tunnel_safe("ngrok", GatewayConfig(host=host, auth_token=TOKEN))


async def test_weak_token_stops_the_start_before_anything_runs(programs):
    gateway = _gateway(auth_token="change-me")
    gateway._tunnel_provider = "cloudflared"
    with pytest.raises(GatewayStartupError):
        await gateway._start_locked()
    assert gateway._server is None and programs.calls == []


def test_weak_token_is_refused_on_reload_while_a_tunnel_is_set():
    gateway = _gateway()
    gateway._check_reloaded_auth_token({"auth_token": "change-me"})  # loopback only: allowed
    gateway._tunnel_provider = "ngrok"
    for weak in ("change-me", "  "):
        with pytest.raises(ValueError, match="placeholder"):
            gateway._check_reloaded_auth_token({"auth_token": weak})


@pytest.mark.parametrize("attribute", ["_tunnel_override", "_tunnel_provider"])
def test_shell_tools_see_a_public_gateway(attribute):
    """Blanket shell approval is for a gateway that only this machine can reach."""
    gateway = _gateway()
    assert gateway._resolve_gateway_bind_host() == "127.0.0.1"
    setattr(gateway, attribute, "ngrok")
    assert gateway._resolve_gateway_bind_host() == "0.0.0.0"


# --- the running gateway -------------------------------------------------


async def test_without_a_tunnel_nothing_changes(programs, capsys):
    async with _running() as gateway:
        assert await _get(gateway) == 200
        assert gateway.config.allowed_origins == []
    assert programs.calls == []
    assert "Public URL" not in capsys.readouterr().out


@pytest.mark.parametrize("bypass", ["", "true"])
async def test_direct_local_request_needs_a_token_with_a_tunnel(programs, capsys, monkeypatch, bypass):
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", bypass)
    async with _running("cloudflared", allowed_origins=["https://ui.example"]) as gateway:
        assert await _get(gateway) == 401
        assert await _get(gateway, Authorization=f"Bearer {TOKEN}") == 200
        assert gateway.config.allowed_origins == ["https://ui.example", CLOUDFLARED]
        page = {"Authorization": f"Bearer {TOKEN}", "Origin": CLOUDFLARED}
        assert await _get(gateway, **page) == 200
        assert programs.processes[0].signals == []
    assert programs.processes[0].signals == [False]
    printed = capsys.readouterr()
    assert f"Public URL: {CLOUDFLARED}" in printed.out
    assert TOKEN not in printed.out + printed.err


async def test_shutdown_ends_the_program_before_serve_returns(programs):
    """After ``serve()`` uvicorn raises SIGTERM again, which can end the process."""
    async with _running("cloudflared") as gateway:
        with patch("uvicorn.Server.shutdown", AsyncMock()):
            await gateway._server.shutdown()
        assert programs.processes[0].signals == [False]


async def test_stop_request_ends_the_wait_for_an_address(programs):
    programs.lines = []
    gateway = _gateway()
    gateway._tunnel_override = "cloudflared"
    with patch("uvicorn.Server.serve", _start_up_only), patch("uvicorn.Server.startup", AsyncMock()):
        task = asyncio.create_task(gateway._start_locked())
        while not programs.processes:
            await asyncio.sleep(0.01)
        gateway._server.should_exit = True
        await asyncio.wait_for(task, 5)
    assert programs.processes[0].signals == [False]
    await gateway.stop()


async def _serve_of_old_uvicorn(server, sockets=None):
    """``uvicorn.Server._serve`` of 0.34, which the package allows."""
    server.config.load()
    server.lifespan = server.config.lifespan_class(server.config)
    await server.startup(sockets=sockets)
    if server.should_exit:
        return
    await server.main_loop()
    await server.shutdown(sockets=sockets)


@pytest.mark.parametrize("serve", [_serve_of_old_uvicorn, uvicorn.Server._serve])
async def test_stop_request_during_the_wait_closes_the_port(programs, serve):
    programs.lines = []
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    gateway = _gateway(port=port)
    gateway._tunnel_override = "cloudflared"
    shutdowns, shutdown = [], uvicorn.Server.shutdown

    async def counted(server, sockets=None):
        shutdowns.append(server)
        await shutdown(server, sockets)

    with patch("uvicorn.Server._serve", serve), patch("uvicorn.Server.shutdown", counted):
        task = asyncio.create_task(gateway._start_locked())
        while not programs.processes:
            await asyncio.sleep(0.01)
        socket.create_connection(("127.0.0.1", port), 5).close()
        gateway._server.should_exit = True
        await asyncio.wait_for(task, 10)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), 5).close()
    assert len(shutdowns) == 1
    await gateway.stop()


@pytest.mark.parametrize("lines", [[], CLOUDFLARED_LINES], ids=["during the wait", "while serving"])
async def test_cancelled_start_closes_the_port(programs, lines):
    programs.lines = lines
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    gateway = _gateway(port=port)
    gateway._tunnel_override = "cloudflared"
    task = asyncio.create_task(gateway._start_locked())
    while not (gateway.config.allowed_origins if lines else programs.processes):
        await asyncio.sleep(0.01)
    socket.create_connection(("127.0.0.1", port), 5).close()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), 5).close()
    assert programs.processes[0].signals == [False]
    await gateway.stop()


@pytest.mark.skipif(os.name != "posix", reason="needs a shell and POSIX signals")
@pytest.mark.parametrize("number, prints_address", [
    (signal.SIGTERM, False), (signal.SIGTERM, True),
    # A closed terminal. (Windows has no SIGHUP.)
    (getattr(signal, "SIGHUP", None), False), (getattr(signal, "SIGHUP", None), True),
])
def test_no_program_is_left_when_a_signal_ends_the_gateway(tmp_path, is_gone, number, prints_address):
    """The real server in its own process, also while it still waits for an address."""
    child, script = tmp_path / "child", tmp_path / "cloudflared"
    script.write_text(
        f'#!/bin/sh\n{f"echo {CLOUDFLARED}" if prints_address else ":"}\necho $$ > "{child}"\nexec sleep 60\n'
    )
    script.chmod(0o755)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    code = textwrap.dedent(f"""
        import asyncio
        from praisonai_bot.gateway.server import WebSocketGateway
        from praisonaiagents.gateway.config import GatewayConfig, SessionConfig
        gateway = WebSocketGateway(config=GatewayConfig(
            port={port}, auth_token="{TOKEN}", session_config=SessionConfig(persist=False)))
        gateway._tunnel_override = "cloudflared"
        asyncio.run(gateway.start())
    """)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
           "PYTHONPATH": os.pathsep.join(sys.path)}
    gateway = subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, text=True)
    try:
        if prints_address:
            assert gateway.stdout.readline().strip() == f"Public URL: {CLOUDFLARED}"
        deadline = time.monotonic() + 60
        while not (child.exists() and child.read_text().strip()):
            assert gateway.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        # The gateway already serves this machine while it waits.
        socket.create_connection(("127.0.0.1", port), 5).close()
        gateway.send_signal(number)
        gateway.wait(30)
        pid = int(child.read_text())
        for _ in range(100):
            if is_gone(pid):
                break
            time.sleep(0.05)
        assert is_gone(pid)
    finally:
        gateway.kill()
        gateway.communicate()
        if child.exists() and child.read_text().strip():
            with suppress(ProcessLookupError, PermissionError):
                os.kill(int(child.read_text()), signal.SIGKILL)


async def test_no_tunnel_opens_when_the_port_is_taken(programs):
    """Else the address would show another program's service."""
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        gateway = _gateway(port=other.getsockname()[1])
        gateway._tunnel_override = "cloudflared"
        with pytest.raises(SystemExit):
            # Not a task: asyncio would raise SystemExit through the loop too.
            await gateway._start_locked()
    assert programs.calls == []


@pytest.mark.parametrize("override, signals", [(None, [False]), ("cloudflared", [])])
async def test_removing_the_yaml_key_closes_the_tunnel_on_reload(programs, tmp_path, override, signals):
    config = {"agents": {"a": {"instructions": "hi"}},
              "channels": {"telegram": {"token": "t", "allowed_users": ["1"]}}}
    path = tmp_path / "gateway.yaml"
    path.write_text(json.dumps(config))
    async with _running("cloudflared") as gateway:
        gateway._tunnel_override = override
        gateway._loaded_config = gateway.load_gateway_config(
            {**config, "gateway": {"tunnel": "cloudflared"}})
        with patch.multiple(gateway, start_channels=AsyncMock(
            side_effect=lambda *_a, **_k: gateway._channel_bots.update(telegram=object())
        ), stop_channels=AsyncMock(), _load_declarative_schedules=lambda *_a: None):
            await gateway.reload_config(str(path))
        gateway._channel_bots.clear()
        assert programs.processes[0].signals == signals
        assert await _get(gateway) == 401  # the access rules stay


@pytest.mark.parametrize("lines", [[], CLOUDFLARED_LINES], ids=["no address", "address"])
async def test_tunnel_removed_while_its_program_is_created_does_not_open(
    programs, monkeypatch, capsys, lines
):
    programs.lines = lines
    creating, created = asyncio.Event(), asyncio.Event()

    async def slow_start(*command, **kwargs):
        creating.set()
        await created.wait()
        return await programs.start(*command, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", slow_start)
    gateway = _gateway()
    gateway._tunnel_provider = "cloudflared"
    gateway._server = SimpleNamespace(should_exit=False)
    opening = asyncio.create_task(gateway._open_tunnel())
    await creating.wait()
    await gateway._close_tunnel()  # as a reload does
    created.set()
    await asyncio.wait_for(opening, 5)
    assert programs.processes[0].signals == [False]
    assert gateway.config.allowed_origins == []
    assert "Public URL" not in capsys.readouterr().out


@pytest.mark.parametrize("override, started", [(None, 0), ("cloudflared", 1)])
async def test_tunnel_removed_before_it_opens_is_not_started(programs, override, started):
    """A reload can come while the gateway still resumes interrupted turns."""
    gateway = _gateway()
    gateway._tunnel_override, gateway._tunnel_provider = override, "cloudflared"
    gateway._loaded_config = {"gateway": {"port": 8765}}
    gateway._server = SimpleNamespace(should_exit=False)
    await gateway._open_tunnel()
    await gateway._close_tunnel()
    assert len(programs.calls) == started


async def test_gateway_serves_locally_when_the_tunnel_fails(programs, caplog):
    programs.lines, programs.exits = [], True
    async with _running("cloudflared") as gateway:
        assert await _get(gateway, Authorization=f"Bearer {TOKEN}") == 200
        assert await _get(gateway) == 401
        assert gateway.config.allowed_origins == []
    assert "No public address" in caplog.text


@pytest.mark.parametrize("provider, last", [(None, "origin_not_allowed"), ("cloudflared", "rate_limited")])
def test_websocket_attempts_are_limited_with_a_tunnel(programs, provider, last):
    from starlette.testclient import TestClient

    async def build():
        async with _running(provider) as gateway:
            return gateway._server.config.app

    with TestClient(asyncio.run(build()), base_url="http://127.0.0.1:8765") as client:
        for _ in range(11):
            with client.websocket_connect("/ws", headers={"origin": "https://foreign.example"}) as ws:
                code = ws.receive_json()["code"]
    assert code == last


@pytest.mark.parametrize("override, started", [(None, "ngrok"), ("cloudflared", "cloudflared")])
def test_yaml_key_opens_a_tunnel_and_the_cli_wins(
    programs, monkeypatch, capsys, model_catalogue_cache, override, started
):
    programs.lines = [*NGROK_LINES, *CLOUDFLARED_LINES]
    gateway = _gateway()
    gateway._tunnel_override = override
    monkeypatch.setattr(gateway, "start", gateway._start_locked)
    monkeypatch.setattr(gateway, "_start_scheduler_tick", lambda *_a, **_k: None)
    monkeypatch.setattr(gateway, "_acquire_state_lock", lambda *_a, **_k: None)
    config = {"agents": {"a": {"instructions": "hi"}}, "gateway": {"tunnel": "ngrok"},
              "channels": {"telegram": {"token": "t", "allowed_users": ["1"]}}}
    monkeypatch.setattr(gateway, "start_channels", AsyncMock())
    with patch("uvicorn.Server.serve", _start_up_only), patch("uvicorn.Server.startup", AsyncMock()):
        asyncio.run(gateway.start_with_config(config))
    assert [command[0] for command, _ in programs.calls] == [f"/opt/{started}"]
    assert "Public URL: https://" in capsys.readouterr().out


def test_yaml_rejects_another_program():
    with pytest.raises(ValueError, match="cloudflared"):
        WebSocketGateway.load_gateway_config({
            "agents": {"a": {"instructions": "hi"}}, "gateway": {"tunnel": "tailscale"},
            "channels": {"telegram": {"token": "t", "allowed_users": ["1"]}},
        })


# --- hardening merged from #8533 ------------------------------------------


@pytest.mark.parametrize("host, expected", [
    ("127.0.0.2", "http://127.0.0.2:8765"),
    ("::1", "http://[::1]:8765"),
])
async def test_tunnel_forwards_to_the_bound_loopback(programs, host, expected):
    tunnel = GatewayTunnel("cloudflared", 8765, host=host)
    assert await tunnel.start() == CLOUDFLARED
    (command, _), = programs.calls
    assert expected in command
    await tunnel.close()


async def test_second_start_is_refused_and_reuse_after_close_works(programs):
    tunnel = GatewayTunnel("cloudflared", 8765)
    assert await tunnel.start() == CLOUDFLARED
    with pytest.raises(GatewayStartupError, match="already started"):
        await tunnel.start()
    assert len(programs.processes) == 1  # no leaked second child
    await tunnel.close()
    assert await tunnel.start() == CLOUDFLARED
    await tunnel.close()
    assert [p.signals for p in programs.processes] == [[False], [False]]


async def test_close_during_pending_spawn_stops_the_child(programs, monkeypatch):
    """Shutdown while subprocess creation is pending must not lose the child."""
    gate = asyncio.Event()
    real_start = programs.start

    async def gated_start(*command, **kwargs):
        await gate.wait()
        return await real_start(*command, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", gated_start)
    tunnel = GatewayTunnel("cloudflared", 8765)
    start_task = asyncio.create_task(tunnel.start())
    await asyncio.sleep(0.05)  # spawn pending, no process handle yet
    close_task = asyncio.create_task(tunnel.close())
    await asyncio.sleep(0.05)
    gate.set()  # child creation finishes after shutdown began
    await asyncio.wait_for(close_task, 5)
    with pytest.raises(asyncio.CancelledError):
        await start_task
    assert programs.processes[0].returncode is not None
    assert tunnel._process is None


async def test_cancelled_close_keeps_ownership_until_the_child_exits(programs):
    programs.stubborn = True
    tunnel = GatewayTunnel("cloudflared", 8765)
    await tunnel.start()
    close_task = asyncio.create_task(tunnel.close())
    await asyncio.sleep(0.05)
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task
    # Termination is still in flight; the handle is not lost.
    assert tunnel._process is programs.processes[0]
    programs.processes[0].end(-15)
    await asyncio.wait_for(tunnel.close(), 5)  # joins the same close
    assert tunnel._process is None
    assert tunnel._reader is None


async def test_close_during_startup_with_caller_cleanup_does_not_hang(programs):
    """Shutdown must wait for startup only, not the caller's whole task."""
    programs.lines = ["INF still starting"]
    tunnel = GatewayTunnel("cloudflared", 8765)

    async def open_tunnel():
        try:
            await tunnel.start()
        except asyncio.CancelledError:
            await asyncio.create_task(tunnel.close())
            raise

    open_task = asyncio.create_task(open_tunnel())
    while not programs.processes:
        await asyncio.sleep(0)
    close_task = asyncio.create_task(tunnel.close())
    try:
        await asyncio.wait_for(close_task, 5)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(open_task, 5)
    finally:
        open_task.cancel()
        close_task.cancel()
        await asyncio.gather(open_task, close_task, return_exceptions=True)
    assert programs.processes[0].returncode is not None
    assert tunnel._process is None


@pytest.mark.parametrize("preconfigured, kept", [
    (["https://ui.example"], ["https://ui.example"]),
    # Already configured before startup: not tunnel-added, keep it.
    ([CLOUDFLARED], [CLOUDFLARED]),
])
async def test_tunnel_origin_is_removed_on_close(programs, preconfigured, kept):
    async with _running("cloudflared", allowed_origins=list(preconfigured)) as gateway:
        assert CLOUDFLARED in gateway.config.allowed_origins
        await gateway._close_tunnel()
        assert gateway.config.allowed_origins == kept


async def test_no_tunnel_opens_once_draining(programs):
    gateway = _gateway()
    gateway._tunnel_provider = "cloudflared"
    gateway._server = SimpleNamespace(should_exit=False)
    gateway._draining = True  # shutdown began before the opener ran
    await gateway._open_tunnel()
    assert programs.calls == []
    assert gateway._tunnel is None


async def test_address_is_not_published_when_shutdown_wins_the_race(
    programs, monkeypatch, capsys
):
    gateway = _gateway()
    gateway._tunnel_provider = "cloudflared"
    gateway._server = SimpleNamespace(should_exit=False)

    class SlowTunnel:
        def __init__(self, provider, port, host="127.0.0.1"):
            self.closed = False

        async def start(self):
            gateway._draining = True  # shutdown begins mid-startup
            return CLOUDFLARED

        async def close(self):
            self.closed = True

    monkeypatch.setattr(tunnel_module, "GatewayTunnel", SlowTunnel)
    await gateway._open_tunnel()
    assert gateway._tunnel is None
    assert CLOUDFLARED not in gateway.config.allowed_origins
    assert "Public URL" not in capsys.readouterr().out


@pytest.mark.parametrize("bind_host, expected", [
    ("", "127.0.0.1"),
    ("0.0.0.0", "127.0.0.1"),
    ("*", "127.0.0.1"),
    ("::", "::1"),  # an IPv6 wildcard listener may not accept IPv4
    ("127.0.0.2", "127.0.0.2"),
    ("::1", "::1"),
    ("localhost", "localhost"),
])
def test_tunnel_target_host(bind_host, expected):
    assert tunnel_target_host(bind_host) == expected


async def test_ready_details_stay_without_a_tunnel(programs, monkeypatch):
    # ``gateway doctor`` probes /ready without credentials; with no
    # tunnel the details it has always read stay, even when loopback
    # bypass is off and the request is unauthenticated.
    monkeypatch.setenv("ALLOW_LOOPBACK_BYPASS", "false")
    async with _running() as gateway:
        transport = httpx.ASGITransport(
            app=gateway._server.config.app, client=("127.0.0.1", 50000)
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            public = await client.get("/ready")
            assert {"ready", "failing", "degraded", "uptime"} <= set(public.json())


async def test_ready_details_need_a_token_with_a_tunnel(programs):
    async with _running("cloudflared") as gateway:
        transport = httpx.ASGITransport(
            app=gateway._server.config.app, client=("127.0.0.1", 50000)
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://127.0.0.1:8765"
        ) as client:
            public = await client.get("/ready")
            assert set(public.json()) == {"ready"}
            authed = await client.get(
                "/ready", headers={"Authorization": f"Bearer {TOKEN}"}
            )
            assert {"ready", "failing", "degraded"} <= set(authed.json())


def test_tunnel_clients_get_their_own_preauth_buckets(programs, monkeypatch):
    """Per-client buckets, incl. a verified address in a second XFF field."""
    seen = []

    class Budget:
        def __init__(self, *args, **kwargs):
            pass

        def acquire(self, ip):
            seen.append(ip)
            return False  # exhausted: rejected before auth

        def release(self, ip):
            pass

    monkeypatch.setattr(
        "praisonai_bot.gateway.rate_limiter.PreauthConnectionBudget", Budget
    )

    async def build():
        async with _running("cloudflared") as gateway:
            return gateway._server.config.app

    app = asyncio.run(build())

    async def connect(headers):
        scope = {
            "type": "websocket", "path": "/ws", "raw_path": b"/ws",
            "query_string": b"", "scheme": "ws",
            "server": ("gateway", 80), "client": ("127.0.0.1", 5555),
            "headers": [(b"host", b"gateway"), *headers],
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

        await asyncio.wait_for(app(scope, receive, send), 5)

    async def scenario():
        # Spoofed prefix in one field, verified client appended by the
        # tunnel program as a separate field: bucket on the verified one.
        await connect([
            (b"x-forwarded-for", b"192.0.2.1"),
            (b"x-forwarded-for", b"203.0.113.9"),
        ])
        await connect([(b"x-forwarded-for", b"198.51.100.7")])
        # No forwarding headers: with a tunnel up there is no loopback
        # exemption, so this is bucketed on the peer too.
        await connect([])

    asyncio.run(scenario())
    assert seen == ["203.0.113.9", "198.51.100.7", "127.0.0.1"]


def test_cli_rejects_an_invalid_tunnel_before_saving_flags(monkeypatch):
    import shutil

    from praisonaiagents.gateway import GATEWAY_FATAL_CONFIG_EXIT_CODE

    from praisonai_bot.cli.features import gateway as gateway_feature

    saved = []
    monkeypatch.setattr(
        gateway_feature, "_persist_start_flags",
        lambda *args, **kwargs: saved.append(args),
    )
    # The env file may supply the PATH the tunnel program is on, so it
    # loads before the executable lookup.
    order = []
    monkeypatch.setattr(
        gateway_feature, "_load_praisonai_env_file",
        lambda: order.append("env"),
    )
    handler = gateway_feature.GatewayHandler()
    for bad in ("", "tailscale"):
        assert handler.start(tunnel=bad) == GATEWAY_FATAL_CONFIG_EXIT_CODE
    monkeypatch.setattr(
        shutil, "which", lambda name: order.append("which") or None
    )
    assert handler.start(tunnel="ngrok") == GATEWAY_FATAL_CONFIG_EXIT_CODE
    assert saved == []
    assert order[-2:] == ["env", "which"]
