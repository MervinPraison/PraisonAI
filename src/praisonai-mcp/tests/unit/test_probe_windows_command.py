"""On Windows, npx/npm are .cmd scripts that Popen cannot find without a full path."""
from unittest import mock

from praisonai_mcp.connect import probe

NPX_CMD = r"C:\Program Files\nodejs\npx.cmd"
NPX_SH = r"C:\Program Files\nodejs\npx"  # extension-less shell script next to npx.cmd


def _which(name, *args, **kwargs):
    # Mimics Windows: the bare name finds the extension-less script, the
    # ".CMD" name finds the real launcher.
    return {"npx": NPX_SH, "npx.CMD": NPX_CMD, "npx.cmd": NPX_CMD}.get(name)


def test_resolve_argv_picks_cmd_not_extensionless_script_on_windows():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.dict(
        probe.os.environ, {"PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    ), mock.patch.object(probe.shutil, "which", side_effect=_which):
        assert probe._resolve_argv(["npx", "-y", "pkg"]) == [NPX_CMD, "-y", "pkg"]


def test_resolve_argv_keeps_explicit_extension_on_windows():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.dict(
        probe.os.environ, {"PATHEXT": ".COM;.EXE;.BAT;.CMD"}
    ), mock.patch.object(probe.shutil, "which", side_effect=_which):
        assert probe._resolve_argv(["npx.cmd", "-y"]) == [NPX_CMD, "-y"]


def test_resolve_argv_keeps_command_when_not_found():
    with mock.patch.object(probe, "_is_windows", return_value=True), mock.patch.object(
        probe.shutil, "which", return_value=None
    ):
        assert probe._resolve_argv(["npx", "-y"]) == ["npx", "-y"]


def test_resolve_argv_unchanged_off_windows():
    with mock.patch.object(probe, "_is_windows", return_value=False):
        assert probe._resolve_argv(["npx", "-y"]) == ["npx", "-y"]