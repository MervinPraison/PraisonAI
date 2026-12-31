"""``PRAISON_SHELL=sandboxed`` on Windows runs commands in Microsoft MXC, once the user allows it.

The first part needs neither Windows nor MXC. The rest runs real commands and is
skipped unless ``PRAISONAI_ALLOW_MXC=1`` is set and MXC works on this machine.
"""

import asyncio
import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features import os_sandbox, shell_exec

# A broken MXC must fail the tests below, so only a missing one or an old Windows skips them.
MXC_WORKS = (os_sandbox.describe_backend() == "mxc"
             and "MXC needs Windows 11" not in os_sandbox.probe_enforcement()[2])
os_sandbox.reset_probe_cache()


@pytest.fixture
def box(monkeypatch, tmp_path):
    """A workspace, a home with a dummy credential and an outside folder, all throwaway."""
    for name in ("workspace", "tmp", "outside", "home/.aws"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "home/.aws/credentials").write_text("dummy-credential")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path / "home"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "home/AppData/Roaming"))
    monkeypatch.setenv(shell_exec.MODE_ENV_VAR, "sandboxed")
    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(tmp_path / "workspace"))
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    monkeypatch.setattr(os_sandbox, "_PROBE_CACHE", None)
    return tmp_path


@pytest.fixture
def windows(monkeypatch, box):
    """Looks like Windows with a ``wxc-exec.exe`` that must not be started."""
    exe = box / "mxc" / "x64" / "wxc-exec.exe"
    exe.parent.mkdir(parents=True)
    exe.touch()
    monkeypatch.setattr(os_sandbox.platform, "system", lambda: "Windows")
    monkeypatch.setattr(os_sandbox.platform, "machine", lambda: "AMD64")
    monkeypatch.setenv("PRAISONAI_ALLOW_MXC", "1")
    monkeypatch.setenv("MXC_BIN_DIR", str(box / "mxc"))
    monkeypatch.setenv("PATH", "")
    never = lambda *a, **kw: pytest.fail(f"started {a}")  # noqa: E731
    monkeypatch.setattr(os_sandbox.subprocess, "run", never)
    monkeypatch.setattr(shell_exec.subprocess, "Popen", never)
    return exe


def _request(wrapper, command="echo hi", cwd=None, env=None):
    value = wrapper.request(command, cwd or wrapper.writable_paths[0], env or {})
    return json.loads(base64.b64decode(value["MXC_CONFIG_BASE64"]))


@pytest.mark.parametrize("value", [None, "", "0", "false"])
def test_the_sandbox_setting_alone_never_starts_mxc(windows, monkeypatch, value):
    monkeypatch.delenv("PRAISONAI_ALLOW_MXC")
    if value is not None:
        monkeypatch.setenv("PRAISONAI_ALLOW_MXC", value)
    assert os_sandbox.describe_backend() == "none"
    assert os_sandbox.build_wrapper() is None
    result = shell_exec.execute_command("echo hi")
    assert result["exit_code"] == 126
    assert "PRAISONAI_ALLOW_MXC=1" in result["error"] and "telemetry" in result["error"]


def test_nothing_changes_on_other_systems(windows, monkeypatch):
    monkeypatch.setattr(os_sandbox.shutil, "which", lambda name: None)
    for system in ("Linux", "Darwin"):
        monkeypatch.setattr(os_sandbox.platform, "system", lambda: system)
        os_sandbox.reset_probe_cache()
        assert os_sandbox.build_wrapper() is None
        assert os_sandbox.probe_enforcement() == (False, "none", "no OS sandbox backend on this platform")


def test_a_missing_launcher_refuses(windows):
    windows.unlink()
    result = shell_exec.execute_command("echo hi")
    assert result["exit_code"] == 126
    assert "wxc-exec.exe was not found" in result["error"]


@pytest.mark.parametrize("output,said", [
    ('{"tier": "appcontainer-dacl"}', "26100.9278"), ("{}", "failed"), ("", "failed"), ("[]", "failed"),
])
def test_windows_that_cannot_enforce_every_rule_refuses(windows, monkeypatch, output, said):
    monkeypatch.setattr(os_sandbox.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=output))
    result = shell_exec.execute_command("echo hi")
    assert result["exit_code"] == 126
    assert said in result["error"]


def test_a_probe_that_fails_is_not_trusted(windows, monkeypatch):
    def run(argv, check=False, **kw):
        if check:
            raise subprocess.CalledProcessError(1, argv)
        return SimpleNamespace(stdout='{"tier": "base-container"}')

    monkeypatch.setattr(os_sandbox.subprocess, "run", run)
    assert "failed" in shell_exec.execute_command("echo hi")["error"]


def test_the_launcher_comes_from_an_absolute_mxc_bin_dir_only(windows, box, monkeypatch):
    assert os_sandbox._find_wxc_exec() == os.path.realpath(windows)
    monkeypatch.chdir(box)
    monkeypatch.setenv("PATH", os.pathsep.join([".", str(windows.parent)]))
    for value in ("mxc", ""):
        monkeypatch.setenv("MXC_BIN_DIR", value)
        assert os_sandbox._find_wxc_exec() is None


@pytest.mark.parametrize("place", ["workspace", "tmp"])
@pytest.mark.parametrize("linked", [False, True])
def test_a_launcher_that_commands_could_replace_is_never_started(windows, box, monkeypatch, place, linked):
    # The windows fixture fails the test when anything is started, also --probe.
    if linked:
        _link(box / place / "mxc", box / "mxc")
    else:
        (box / "mxc").rename(box / place / "mxc")
    monkeypatch.setenv("MXC_BIN_DIR", str(box / place / "mxc"))
    result = shell_exec.execute_command("echo hi")
    assert result["exit_code"] == 126
    assert "commands could replace" in result["error"]


def test_a_moved_appdata_is_hidden_too(windows, box, monkeypatch):
    (box / "outside/gcloud").mkdir()
    monkeypatch.setenv("APPDATA", str(box / "outside"))
    assert os.path.realpath(box / "outside/gcloud") in _request(os_sandbox.build_wrapper())["filesystem"]["deniedPaths"]


@pytest.mark.parametrize("network,access", [(False, "deny"), (True, "allow")])
def test_the_request_holds_the_rules(windows, box, network, access):
    workspace = os.path.realpath(box / "workspace")
    wrapper = os_sandbox.build_wrapper([workspace], network=network)
    request = _request(wrapper, "echo a > b", env={"NAME": "value"})
    files = request["filesystem"]
    assert files["readwritePaths"] == [workspace, os.path.realpath(box / "tmp")]
    assert files["deniedPaths"] == [os.path.realpath(box / "home/.aws")]
    assert "C:\\" in files["readonlyPaths"]
    assert request["process"]["cwd"] == workspace
    assert request["process"]["env"] == ["NAME=value"]
    assert request["process"]["commandLine"].endswith('cmd.exe /d /s /c "echo a > b"')
    assert request["network"] == {
        "egress": {"default": access}, "ingress": {"default": access, "hostLoopback": access}}


def test_a_writable_drive_is_not_also_read_only(windows):
    for drive in ("D:\\", "d:\\"):
        request = _request(os_sandbox.MxcWrapper("mxc", ["wxc-exec.exe"], [drive]), cwd=".")
        assert "D:\\" not in request["filesystem"]["readonlyPaths"]


def test_a_writable_drive_normalized_with_normcase_is_excluded(windows, monkeypatch):
    import ntpath

    monkeypatch.setattr(os.path, "normcase", ntpath.normcase)
    request = _request(os_sandbox.MxcWrapper("mxc", ["wxc-exec.exe"], ["d:/"]), cwd=".")
    assert "D:\\" not in request["filesystem"]["readonlyPaths"]


def test_what_mxc_cannot_protect_is_refused(windows, box):
    def refused(workspace, command="echo hi", env=None):
        wrapper = os_sandbox.build_wrapper([str(workspace)])
        with pytest.raises(os_sandbox.SandboxUnavailable) as error:
            wrapper.request(command, str(workspace), env or {})
        return str(error.value)

    assert "wxc-exec.exe" in refused(box / "mxc")
    assert "too large" in refused(box / "workspace", env={"BIG": "x" * 32_000})
    # Exact match or subfolder of a hidden credential dir must not overlap deniedPaths.
    assert ".aws" in refused(box / "home/.aws")
    (box / "home/.aws/sub").mkdir()
    assert ".aws" in refused(box / "home/.aws/sub")
    # Renaming .config would take the hidden folder out of its rule.
    (box / "home/.config/gcloud").mkdir(parents=True)
    assert ".config" in refused(box / "home")


def test_inside_matches_exact_equality():
    assert os_sandbox._inside("/tmp/secret", "/tmp/secret")
    assert os_sandbox._inside("/tmp/secret/sub", "/tmp/secret")
    assert not os_sandbox._inside("/tmp/secret-other", "/tmp/secret")


@pytest.mark.parametrize("place", ["workspace", "tmp"])
@pytest.mark.parametrize("linked", [False, True])
def test_direct_probe_enforcement_never_starts_an_untrusted_launcher(windows, box, monkeypatch, place, linked):
    # The windows fixture fails the test if subprocess.run is invoked at all.
    if linked:
        _link(box / place / "mxc", box / "mxc")
    else:
        (box / "mxc").rename(box / place / "mxc")
    monkeypatch.setenv("MXC_BIN_DIR", str(box / place / "mxc"))
    enforcing, backend, detail = os_sandbox.probe_enforcement()
    assert enforcing is False
    assert backend == "mxc"
    assert "commands could replace" in detail


def test_direct_probe_enforcement_checks_cwd_when_workspace_unset(windows, box, monkeypatch):
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    (box / "mxc").rename(box / "workspace" / "mxc")
    monkeypatch.chdir(box / "workspace")
    monkeypatch.setenv("MXC_BIN_DIR", str(box / "workspace" / "mxc"))
    enforcing, backend, detail = os_sandbox.probe_enforcement()
    assert enforcing is False
    assert backend == "mxc"
    assert "commands could replace" in detail


def test_mxc_wrapper_wrap_fails_closed(windows, box):
    wrapper = os_sandbox.build_wrapper([str(box / "workspace")])
    with pytest.raises(os_sandbox.SandboxUnavailable, match="MXC_CONFIG_BASE64"):
        wrapper.wrap(["cmd.exe", "/c", "echo hi"])


def test_env_security_blocks_praisonai_allow_mxc():
    from praisonai_code.cli.legacy import env_security

    assert "PRAISONAI_ALLOW_MXC" in env_security._BLOCKED_ENV_KEYS
    for key in ("PRAISONAI_ALLOW_MXC", "praisonai_allow_mxc"):
        with pytest.raises(ValueError, match="not allowed"):
            env_security._validate_env_key(key)


@pytest.mark.parametrize("value,expected", [
    (None, False), ("", False), ("0", False), ("false", False), ("no", False),
    ("1", True), ("true", True), ("YES", True), (" True ", True),
])
def test_cli_init_checks_allow_mxc_boolean_not_truthiness(monkeypatch, value, expected):
    import importlib
    import praisonai_code.cli as cli_pkg

    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.delenv("PRAISONAI_ALLOW_MXC", raising=False)
    if value is not None:
        monkeypatch.setenv("PRAISONAI_ALLOW_MXC", value)
    monkeypatch.setattr(os, "name", "nt")
    importlib.reload(cli_pkg)
    assert ("NoDefaultCurrentDirectoryInExePath" in os.environ) is expected


def _link(path, target):
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target)


def test_a_workspace_that_became_a_link_is_refused(windows, box):
    # Commands can write to the temp folder, so they can replace a workspace in it.
    workspace = box / "tmp/project"
    workspace.mkdir()
    _link(box / "shortcut", workspace)
    paths = [workspace, box / "shortcut"]  # the user's own link outside is fine
    for path in paths:
        assert os_sandbox.build_wrapper([str(path)]).request("echo hi", str(path), {})
    workspace.rmdir()
    _link(workspace, box / "outside")
    for path in paths:
        result = shell_exec._run_real_shell(
            "echo hi", None, 10, None, 1000, contained=True, writable_paths=[str(path)])
        assert result["exit_code"] == 126
        assert "goes through a link" in result["error"]


@pytest.mark.parametrize("command,operator", [
    ("echo a; echo b", ";"), ("echo $(ver)", "$("), ('echo "`ver`"', "`"),
    ("echo a\necho b", "\n"), ("python -c 'print(1)'", "'"),
])
def test_syntax_that_cmd_would_ignore_is_refused(windows, box, command, operator):
    result = shell_exec._run_real_shell(command, None, 10, None, 1000, contained=True)
    assert result["exit_code"] == 126
    assert result["shell_syntax"] == operator


def test_only_the_command_gets_the_callers_env(windows, box, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-key")
    seen = {}

    def popen(argv, **kw):
        seen.update(kw, argv=argv)
        raise OSError("not started")

    monkeypatch.setattr(shell_exec.subprocess, "Popen", popen)
    shell_exec._run_real_shell("set", None, 10, {"NAME": "value"}, 1000, contained=True)
    request = json.loads(base64.b64decode(seen["env"].pop("MXC_CONFIG_BASE64")))
    assert "NAME=value" in request["process"]["env"]
    assert "NAME" not in seen["env"]
    assert "dummy-key" not in str(request) + str(seen)
    assert seen["argv"] == [os.path.realpath(windows), "--config-env"]
    assert seen["cwd"] == os.path.dirname(os.path.realpath(windows))


# --- Real commands ---------------------------------------------------------

real = pytest.mark.skipif(not MXC_WORKS, reason="needs PRAISONAI_ALLOW_MXC=1 and a working MXC")


@real
def test_normal_work_in_the_workspace(box):
    (box / "workspace/sub dir").mkdir()
    result = shell_exec.execute_command(
        'echo "a & b"> f.txt && type f.txt | findstr b && echo %NAME%',
        cwd=str(box / "workspace/sub dir"), env={"NAME": "value"})
    assert result["success"] is True, result
    assert result["sandbox"] == "mxc"
    assert result["stdout"].split() == ['"a', "&", 'b"', "value"]
    assert (box / "workspace/sub dir/f.txt").exists()
    assert shell_exec.execute_command("exit 7")["exit_code"] == 7


@real
def test_files_outside_the_workspace_stay_unchanged(box):
    kept = box / "outside/kept.txt"
    kept.write_text("before")
    for command in (f'echo x> "{kept}"', f'del "{kept}"', f'echo x> "{box / "outside/new.txt"}"'):
        result = shell_exec.execute_command(f"echo started& {command}")
        assert "started" in result["stdout"], result
    assert [p.name for p in (box / "outside").iterdir()] == ["kept.txt"]
    assert kept.read_text() == "before"
    assert "before" in shell_exec.execute_command(f'type "{kept}"')["stdout"]


@real
@pytest.mark.parametrize("workspace", ["workspace", "home"])
def test_a_hidden_credential_stays_hidden_and_in_place(box, monkeypatch, workspace):
    monkeypatch.setenv("PRAISONAI_WORKSPACE", str(box / workspace))
    secret = box / "home/.aws"
    result = shell_exec.execute_command(
        f'type "{secret}\\credentials" & ren "{secret}" moved & type "{box}\\home\\moved\\credentials"')
    assert result["sandbox"] == "mxc"
    assert "dummy-credential" not in result["stdout"] + result["stderr"]
    assert (secret / "credentials").read_text() == "dummy-credential"


@real
@pytest.mark.parametrize("network", [False, True])
def test_network_off_means_off(box, network):
    server = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    server.RequestHandlerClass = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {
        "log_message": lambda *a: None})
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = shell_exec.run_shell_command(
            f"curl.exe -s -m 5 -o nul http://127.0.0.1:{server.server_port}/", network=network)
    finally:
        server.shutdown()
        server.server_close()
    assert result["sandbox"] == "mxc"
    assert result["exit_code"] in ((0,) if network else (7, 28))  # curl ran but could not connect


@real
def test_a_timeout_ends_what_the_command_started(box):
    (box / "workspace/child.py").write_text(
        "import time\nopen('early.txt', 'w')\ntime.sleep(5)\nopen('late.txt', 'w')\n")
    run = f'"{sys.executable}" child.py'
    result = shell_exec.execute_command(f'start "" /b {run} & {run}', timeout=3)
    assert result["exit_code"] == 124
    assert (box / "workspace/early.txt").exists()
    threading.Event().wait(4)
    assert not (box / "workspace/late.txt").exists()


@real
@pytest.mark.parametrize("on", [True, False])
def test_programs_are_not_started_from_the_workspace(box, monkeypatch, on):
    # taskkill, which ends a command after a timeout, and git are started by name.
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)
    monkeypatch.chdir(box / "workspace")
    copied = shell_exec.execute_command('copy "%ComSpec%" taskkill.exe')
    assert copied["success"] is True, copied
    if not on:
        monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath")
    ran = subprocess.run(["taskkill", "/c", "echo planted"], capture_output=True, text=True).stdout
    assert ("planted" in ran) is not on


@real
def test_an_approved_acp_step_is_contained_too(box):
    from praisonai_code.cli.features import action_orchestrator as ao

    orchestrator = ao.ActionOrchestrator(
        SimpleNamespace(config=SimpleNamespace(workspace=str(box / "workspace"))))
    target = f'echo ok> in.txt & echo x> "{box / "outside/new.txt"}"'
    step = ao.ActionStep(id="s", action_type=ao.ActionType.SHELL_COMMAND, description="run", target=target)
    result = asyncio.run(orchestrator._apply_step(step))
    assert result["returncode"] != 0
    assert (box / "workspace/in.txt").exists()
    assert not (box / "outside/new.txt").exists()
