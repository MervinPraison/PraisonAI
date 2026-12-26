"""Deterministic unit tests for DockerGuiSandbox and LumeVmSandbox."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import praisonai_sandbox
from praisonaiagents.sandbox import SandboxStatus
from praisonai_sandbox.gui_desktop import (
    DockerGuiSandbox,
    GuiDesktopConfig,
    LumeVmSandbox,
)


def _make_fake_proc(returncode: int = 0, stdout: bytes = b"", stderr: bytes = b""):
    proc = MagicMock()
    proc.returncode = returncode
    proc.communicate = AsyncMock(return_value=(stdout, stderr))
    proc.wait = AsyncMock(return_value=returncode)
    proc.kill = MagicMock()
    return proc


def test_lazy_exports_from_package_root():
    assert praisonai_sandbox.GuiDesktopConfig is GuiDesktopConfig
    assert praisonai_sandbox.DockerGuiSandbox is DockerGuiSandbox
    assert praisonai_sandbox.LumeVmSandbox is LumeVmSandbox


def test_gui_desktop_config_defaults_and_validation():
    cfg = GuiDesktopConfig()
    assert cfg.bind_host == "127.0.0.1"
    assert cfg.resolution == "1280x800x24"
    assert cfg.display == ":99"
    assert cfg.window_manager == "openbox"

    with pytest.raises(ValueError, match="display"):
        GuiDesktopConfig(display="bad-display")
    with pytest.raises(ValueError, match="novnc_port"):
        GuiDesktopConfig(novnc_port=70000)
    with pytest.raises(ValueError, match="memory_mb"):
        GuiDesktopConfig(memory_mb=64)


def test_docker_gui_sandbox_loopback_command_builder():
    cfg = GuiDesktopConfig(
        image="praisonai/desktop:test",
        width=1440,
        height=900,
        novnc_port=6081,
        webrtc_port=8081,
        expose_vnc=True,
    )
    sb = DockerGuiSandbox(config=cfg, container_name="gui-test-1")
    cmd = sb.build_run_command()

    assert cmd[:4] == ["docker", "run", "-d", "--rm"]
    assert "--name" in cmd and "gui-test-1" in cmd
    assert "127.0.0.1:6081:6081" in cmd
    assert "127.0.0.1:5900:5900" in cmd
    assert "127.0.0.1:8081:8081" in cmd
    assert "DISPLAY=:99" in cmd
    assert "SCREEN_WIDTH=1440" in cmd
    assert "praisonai/desktop:test" in cmd
    script = cmd[-1]
    assert "Xvfb :99 -screen 0 1440x900x24" in script
    assert "openbox &" in script
    assert "websockify" in script
    assert "neko serve" in script
    assert sb.novnc_url == "http://127.0.0.1:6081/vnc.html"
    assert sb.webrtc_url == "http://127.0.0.1:8081/"


def test_docker_gui_sandbox_non_loopback_requires_bind_token(monkeypatch):
    monkeypatch.delenv("PRAISONAI_GUI_SANDBOX_TOKEN", raising=False)
    cfg = GuiDesktopConfig(bind_host="0.0.0.0")
    sb = DockerGuiSandbox(config=cfg, container_name="gui-exposed")

    with pytest.raises(ValueError, match="refuses to bind non-loopback host"):
        sb.build_run_command()

    cfg_with_token = GuiDesktopConfig(bind_host="0.0.0.0", auth_token="secret-token-123")
    sb_ok = DockerGuiSandbox(config=cfg_with_token, container_name="gui-authed")
    cmd = sb_ok.build_run_command()
    assert "0.0.0.0:6080:6080" in cmd
    assert "PRAISONAI_GUI_AUTH_TOKEN=secret-token-123" in cmd


def test_docker_gui_sandbox_lifecycle_and_exec_mocked():
    sb = DockerGuiSandbox(container_name="gui-life")
    start_proc = _make_fake_proc(0, stdout=b"cid-abc123\n")
    exec_proc = _make_fake_proc(0, stdout=b"xrandr-ok\n")
    stop_proc = _make_fake_proc(0)

    async def _run():
        with patch(
            "asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=[start_proc, exec_proc, stop_proc]),
        ) as mock_exec:
            cid = await sb.start()
            assert cid == "cid-abc123"
            assert sb.get_status()["running"] is True

            res = await sb.run_command(["xrandr", "--query"])
            assert res.exit_code == 0
            assert "xrandr-ok" in res.stdout
            exec_args = mock_exec.call_args_list[1].args
            assert exec_args[:4] == ("docker", "exec", "-e", "DISPLAY=:99")
            assert "cid-abc123" in exec_args

            await sb.stop()
            assert sb.get_status()["running"] is False
            stop_args = mock_exec.call_args_list[2].args
            assert stop_args == ("docker", "rm", "-f", "cid-abc123")

    asyncio.run(_run())


def test_lume_vm_sandbox_commands_and_bind_guard(monkeypatch):
    monkeypatch.delenv("PRAISONAI_GUI_SANDBOX_TOKEN", raising=False)

    vm = LumeVmSandbox(
        "macos-agent-1",
        os_type="macos",
        cpu=4,
        memory_gb=8,
        disk_size_gb=60,
        display="1440x900",
        shared_dirs=[("/tmp/work", "ro")],
    )
    assert vm.sandbox_type == "lume-vm"
    assert vm.build_create_command() == [
        "lume",
        "create",
        "macos-agent-1",
        "--os",
        "macos",
        "--cpu",
        "4",
        "--memory",
        "8GB",
        "--disk-size",
        "60GB",
        "--display",
        "1440x900",
    ]
    run_cmd = vm.build_run_command()
    assert run_cmd == [
        "lume",
        "run",
        "macos-agent-1",
        "--vnc-port",
        "5900",
        "--no-display",
        "--shared-dir",
        "/tmp/work:ro",
    ]
    assert vm.build_stop_command() == ["lume", "stop", "macos-agent-1"]
    assert vm.build_delete_command() == ["lume", "delete", "macos-agent-1", "--force"]

    with pytest.raises(ValueError, match="refuses to bind non-loopback host"):
        LumeVmSandbox("macos-exposed", bind_host="0.0.0.0")

    with pytest.raises(ValueError, match="refuses to bind non-loopback host"):
        LumeVmSandbox("macos-exposed-tok", bind_host="0.0.0.0", auth_token="secret")

    # Even if bind_host is mutated after __init__, build_run_command refuses.
    vm.bind_host = "0.0.0.0"
    with pytest.raises(ValueError, match="refuses to bind non-loopback host"):
        vm.build_run_command()


def test_lume_vm_sandbox_lifecycle_mocked():
    vm = LumeVmSandbox("linux-agent-1", os_type="linux", headless=True)
    start_proc = _make_fake_proc(0, stdout=b"started\n")
    stop_proc = _make_fake_proc(0)
    del_proc = _make_fake_proc(0)

    async def _run():
        with patch(
            "asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=[start_proc, stop_proc, del_proc]),
        ) as mock_exec:
            status = await vm.start()
            assert status["running"] is True
            assert mock_exec.call_args_list[0].args[:3] == ("lume", "run", "linux-agent-1")

            await vm.delete()
            assert vm.get_status()["running"] is False
            assert mock_exec.call_args_list[1].args == ("lume", "stop", "linux-agent-1")
            assert mock_exec.call_args_list[2].args == ("lume", "delete", "linux-agent-1", "--force")

    asyncio.run(_run())


def test_docker_gui_sandbox_auth_script_never_uses_nopw(monkeypatch):
    monkeypatch.delenv("PRAISONAI_GUI_SANDBOX_TOKEN", raising=False)

    # Non-loopback with token + WebRTC: never -nopw, writes 0600 -rfbauth, sets NEKO_MEMBER_PASSWORD.
    cfg = GuiDesktopConfig(
        bind_host="0.0.0.0",
        auth_token="super-secret-token",
        webrtc_port=8081,
    )
    sb = DockerGuiSandbox(config=cfg, container_name="gui-auth-1")
    cmd = sb.build_run_command()
    script = cmd[-1]

    assert "-nopw" not in script
    assert "umask 077" in script
    assert "chmod 600 /tmp/.vncpass" in script
    assert '-storepasswd "$PRAISONAI_GUI_AUTH_TOKEN" /tmp/.vncpass' in script
    assert "-rfbauth /tmp/.vncpass" in script
    assert 'NEKO_MEMBER_PASSWORD="$PRAISONAI_GUI_AUTH_TOKEN"' in script
    # Secret must never be interpolated into the shell script itself.
    assert "super-secret-token" not in script
    assert "PRAISONAI_GUI_AUTH_TOKEN=super-secret-token" in cmd

    # Even direct build_entrypoint_script() on non-loopback with auth_token=None never emits -nopw.
    cfg_no_tok = GuiDesktopConfig(bind_host="0.0.0.0", webrtc_port=8081)
    sb_no_tok = DockerGuiSandbox(config=cfg_no_tok, container_name="gui-auth-2")
    direct_script = sb_no_tok.build_entrypoint_script()
    assert "-nopw" not in direct_script
    assert "-rfbauth /tmp/.vncpass" in direct_script
    assert 'NEKO_MEMBER_PASSWORD="$PRAISONAI_GUI_AUTH_TOKEN"' in direct_script

    # Loopback with explicit auth_token also enforces -rfbauth and omits -nopw.
    cfg_loop_tok = GuiDesktopConfig(
        bind_host="127.0.0.1",
        auth_token="local-secret",
        webrtc_port=8081,
    )
    sb_loop_tok = DockerGuiSandbox(config=cfg_loop_tok, container_name="gui-auth-3")
    loop_script = sb_loop_tok.build_run_command()[-1]
    assert "-nopw" not in loop_script
    assert "-rfbauth /tmp/.vncpass" in loop_script
    assert 'NEKO_MEMBER_PASSWORD="$PRAISONAI_GUI_AUTH_TOKEN"' in loop_script

    # Loopback without auth_token uses -nopw.
    cfg_loop = GuiDesktopConfig(bind_host="127.0.0.1")
    sb_loop = DockerGuiSandbox(config=cfg_loop, container_name="gui-loop")
    assert "-nopw" in sb_loop.build_run_command()[-1]

    # IPv6 loopback is accepted and bracketed cleanly in ports and URLs.
    cfg_v6 = GuiDesktopConfig(bind_host="::1", novnc_port=6082, webrtc_port=8082)
    sb_v6 = DockerGuiSandbox(config=cfg_v6, container_name="gui-v6")
    cmd_v6 = sb_v6.build_run_command()
    assert "[::1]:6082:6082" in cmd_v6
    assert "[::1]:8082:8082" in cmd_v6
    assert sb_v6.novnc_url == "http://[::1]:6082/vnc.html"
    assert sb_v6.webrtc_url == "http://[::1]:8082/"


def test_gui_desktop_and_lume_reject_flag_injection():
    # Bad image (flag injection, whitespace, control char, empty)
    for bad_image in ("-eFOO=BAR", "--privileged", "repo/img --flag", "img\nid", ""):
        with pytest.raises(ValueError, match="image"):
            GuiDesktopConfig(image=bad_image)
        with pytest.raises(ValueError, match="image"):
            LumeVmSandbox("vm-ok", image=bad_image)

    # Bad bind_host (flag injection, port smuggling, whitespace, empty)
    for bad_host in ("-p", "--net=host", "127.0.0.1:8080", "127.0.0.1 foo", "bad host!", ""):
        with pytest.raises(ValueError, match="bind_host"):
            GuiDesktopConfig(bind_host=bad_host)
        with pytest.raises(ValueError, match="bind_host"):
            LumeVmSandbox("vm-ok", bind_host=bad_host)

    # Bad env keys
    for bad_key in ("-e", "BAD KEY", "123START", "FOO=BAR", ""):
        with pytest.raises(ValueError, match="env key"):
            GuiDesktopConfig(env={bad_key: "val"})

    sb = DockerGuiSandbox(container_name="gui-env-test")
    with pytest.raises(ValueError, match="env key"):
        sb.build_run_command(extra_env={"BAD-KEY": "1"})

    # Bad Lume display
    for bad_display in ("1280x800;id", "--flag", "1280", "0x800", "1280x0", ""):
        with pytest.raises(ValueError, match="display"):
            LumeVmSandbox("vm-ok", display=bad_display)

    # Bad shared_dirs (colon injection, leading dash, invalid mode)
    with pytest.raises(ValueError, match="shared_dirs"):
        LumeVmSandbox("vm-ok", shared_dirs=[("/etc:rw", "ro")])
    with pytest.raises(ValueError, match="shared_dirs"):
        LumeVmSandbox("vm-ok", shared_dirs=[("--privileged", "ro")])
    with pytest.raises(ValueError, match="shared_dirs"):
        LumeVmSandbox("vm-ok", shared_dirs=[("/tmp/work", "exec")])


def test_availability_checks_log_debug_on_failure(caplog):
    sb = DockerGuiSandbox(container_name="gui-avail", docker_bin="nonexistent-docker-bin")
    with caplog.at_level("DEBUG", logger="praisonai_sandbox.gui_desktop"):
        with patch("subprocess.run", side_effect=OSError("boom")):
            assert sb.is_available is False
    assert any("DockerGuiSandbox availability check failed" in r.message for r in caplog.records)

    caplog.clear()
    vm = LumeVmSandbox("vm-avail", lume_bin="lume")
    with caplog.at_level("DEBUG", logger="praisonai_sandbox.gui_desktop"):
        with patch("shutil.which", return_value="/usr/local/bin/lume"):
            with patch("subprocess.run", side_effect=OSError("lume boom")):
                assert vm.is_available is False
    assert any("LumeVmSandbox availability check failed" in r.message for r in caplog.records)


def test_docker_gui_sandbox_dynamic_free_port_resolution():
    # GuiDesktopConfig allows 0 for OS-assigned ephemeral loopback ports
    cfg = GuiDesktopConfig(vnc_port=0, novnc_port=0, webrtc_port=0)
    sb1 = DockerGuiSandbox(config=cfg, container_name="gui-dyn-1")
    sb2 = DockerGuiSandbox(config=cfg, container_name="gui-dyn-2")

    # Original config stays untouched (0); each sandbox resolves concrete unique ports
    assert cfg.vnc_port == 0 and cfg.novnc_port == 0 and cfg.webrtc_port == 0
    assert 1 <= sb1.config.vnc_port <= 65535
    assert 1 <= sb1.config.novnc_port <= 65535
    assert 1 <= sb1.config.webrtc_port <= 65535
    assert len({sb1.config.vnc_port, sb1.config.novnc_port, sb1.config.webrtc_port}) == 3
    assert 1 <= sb2.config.novnc_port <= 65535

    cmd = sb1.build_run_command()
    assert f"127.0.0.1:{sb1.config.novnc_port}:{sb1.config.novnc_port}" in cmd
    assert f"127.0.0.1:{sb1.config.webrtc_port}:{sb1.config.webrtc_port}" in cmd
    assert sb1.novnc_url == f"http://127.0.0.1:{sb1.config.novnc_port}/vnc.html"


def test_lume_vm_sandbox_detached_start_does_not_hang_plus_clone_and_ssh():
    vm = LumeVmSandbox("macos-detached-1", os_type="macos", headless=True, vnc_port=0)
    assert 1 <= vm.vnc_port <= 65535

    # Simulate a live foreground `lume run` process (returncode=None) whose communicate()
    # would block forever if awaited!
    live_proc = MagicMock()
    live_proc.returncode = None
    live_proc.pid = 42424
    live_proc.communicate = AsyncMock(side_effect=AssertionError("start() must NOT await communicate() on live lume run!"))
    live_proc.terminate = MagicMock()
    live_proc.kill = MagicMock()
    live_proc.wait = AsyncMock(return_value=0)

    ssh_proc = _make_fake_proc(0, stdout=b"hello-from-vm\n")
    clone_proc = _make_fake_proc(0, stdout=b"cloned\n")
    stop_proc = _make_fake_proc(0)

    async def _run():
        with patch(
            "asyncio.create_subprocess_exec",
            new=AsyncMock(side_effect=[live_proc, ssh_proc, clone_proc, stop_proc]),
        ) as mock_exec:
            status = await vm.start()
            assert status["running"] is True
            assert status["pid"] == 42424
            # Launched detached with start_new_session=True
            assert mock_exec.call_args_list[0].kwargs.get("start_new_session") is True
            live_proc.communicate.assert_not_awaited()

            # run_command invokes `lume ssh`
            res = await vm.run_command(["echo", "hello"])
            assert res.exit_code == 0
            assert "hello-from-vm" in res.stdout
            assert mock_exec.call_args_list[1].args[:4] == (
                "lume",
                "ssh",
                "macos-detached-1",
                "--",
            )

            # clone returns a new LumeVmSandbox targeting cloned VM
            cloned = await vm.clone("macos-detached-clone")
            assert isinstance(cloned, LumeVmSandbox)
            assert cloned.vm_name == "macos-detached-clone"
            assert mock_exec.call_args_list[2].args == (
                "lume",
                "clone",
                "macos-detached-1",
                "macos-detached-clone",
            )

            # stop runs `lume stop` AND terminates the detached process cleanly
            await vm.stop()
            assert vm.get_status()["running"] is False
            live_proc.terminate.assert_called_once()
            live_proc.wait.assert_awaited_once()

    asyncio.run(_run())


def test_lume_vm_sandbox_api_url_validation_and_http_lifecycle():
    with pytest.raises(ValueError, match="refuses non-loopback api_url"):
        LumeVmSandbox("vm-bad-api", api_url="http://192.168.1.50:7777")

    vm = LumeVmSandbox("vm-http-1", api_url="http://127.0.0.1:7777")
    calls = []

    async def _fake_api(method, path, payload=None, *, timeout=30.0):
        calls.append((method, path, payload))
        return {"ok": True}

    async def _run():
        with patch.object(vm, "_api_request", side_effect=_fake_api):
            st = await vm.start()
            assert st["running"] is True
            forked = await vm.fork("vm-http-fork")
            assert forked.vm_name == "vm-http-fork"
            await vm.stop()
            assert vm.get_status()["running"] is False

    asyncio.run(_run())
    assert calls[0][:2] == ("POST", "/lume/vms/vm-http-1/run")
    assert calls[1] == ("POST", "/lume/vms/clone", {"name": "vm-http-1", "newName": "vm-http-fork"})
    assert calls[2][:2] == ("POST", "/lume/vms/vm-http-1/stop")


@pytest.mark.parametrize("make,what", [
    (lambda: DockerGuiSandbox(container_name="gui-slow"), "GUI sandbox command"),
    (lambda: LumeVmSandbox("vm-slow"), "Lume VM command"),
])
def test_run_command_time_limit_failure_and_exit_code(make, what):
    sb = make()
    sb._is_running = True
    slow = _make_fake_proc(None)
    slow.communicate = AsyncMock(side_effect=asyncio.TimeoutError)
    ended = _make_fake_proc(3, stdout=b"out\xff", stderr=b"err")

    async def _run():
        with patch("asyncio.create_subprocess_exec",
                   new=AsyncMock(side_effect=[slow, OSError("no such program"), ended])) as spawn:
            return [await sb.run_command("x", timeout=2.5) for _ in range(3)], spawn.call_args_list

    (late, failed, done), calls = asyncio.run(_run())
    assert (late.status, late.error, late.duration_seconds, late.exit_code) == (
        SandboxStatus.TIMEOUT, f"{what} timed out after 2.5s", 2.5, None)
    slow.kill.assert_called_once_with()
    slow.wait.assert_awaited_once_with()
    assert (failed.status, failed.error) == (SandboxStatus.FAILED, "no such program")
    assert (done.status, done.exit_code, done.stdout, done.stderr, done.error) == (
        SandboxStatus.COMPLETED, 3, "out\ufffd", "err", None)
    for result in (late, failed, done):
        assert result.execution_id and result.started_at <= result.completed_at
    for call in calls:
        assert call.kwargs == {"stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE}
