"""Windows stdio MCP launch: resolve npx.cmd and stop spawned process trees."""
from unittest import mock

from praisonai_mcp.connect import stdio_launch

NPX_CMD = r"C:\Program Files\nodejs\npx.cmd"
NPX_SH = r"C:\Program Files\nodejs\npx"
NPX_PS1 = r"C:\Program Files\nodejs\npx.ps1"


def _which(name, *args, **kwargs):
    return {
        "npx": NPX_SH,
        "npx.COM": None,
        "npx.EXE": None,
        "npx.BAT": None,
        "npx.CMD": NPX_CMD,
        "npx.cmd": NPX_CMD,
        "npx.PS1": NPX_PS1,
        "npx.ps1": NPX_PS1,
    }.get(name)


def test_resolve_stdio_argv_picks_cmd_not_extensionless_script():
    with mock.patch.object(stdio_launch, "is_windows", return_value=True), mock.patch.object(
        stdio_launch.shutil, "which", side_effect=_which
    ):
        assert stdio_launch.resolve_stdio_argv(["npx", "-y", "pkg"]) == [NPX_CMD, "-y", "pkg"]


def test_resolve_stdio_argv_keeps_explicit_cmd_extension():
    with mock.patch.object(stdio_launch, "is_windows", return_value=True), mock.patch.object(
        stdio_launch.shutil, "which", side_effect=_which
    ):
        assert stdio_launch.resolve_stdio_argv(["npx.cmd", "-y"]) == [NPX_CMD, "-y"]


def test_resolve_stdio_argv_never_picks_ps1():
    def which_ps1_and_cmd(name, *args, **kwargs):
        if name in ("npx.PS1", "npx.ps1"):
            return NPX_PS1
        if name in ("npx.CMD", "npx.cmd"):
            return NPX_CMD
        return None

    with mock.patch.object(stdio_launch, "is_windows", return_value=True), mock.patch.object(
        stdio_launch.shutil, "which", side_effect=which_ps1_and_cmd
    ):
        assert stdio_launch.resolve_stdio_argv(["npx", "-y"]) == [NPX_CMD, "-y"]


def test_resolve_stdio_argv_unresolved_when_only_ps1_exists():
    def which_only_ps1(name, *args, **kwargs):
        return NPX_PS1 if name in ("npx.PS1", "npx.ps1") else None

    with mock.patch.object(stdio_launch, "is_windows", return_value=True), mock.patch.object(
        stdio_launch.shutil, "which", side_effect=which_only_ps1
    ):
        assert stdio_launch.resolve_stdio_argv(["npx"]) == ["npx"]


def test_resolve_stdio_argv_unchanged_off_windows():
    with mock.patch.object(stdio_launch, "is_windows", return_value=False):
        assert stdio_launch.resolve_stdio_argv(["npx", "-y"]) == ["npx", "-y"]


def test_stop_subprocess_tree_uses_taskkill_on_windows():
    proc = mock.Mock()
    proc.poll.return_value = None
    proc.pid = 4242

    with mock.patch.object(stdio_launch, "is_windows", return_value=True), mock.patch.object(
        stdio_launch, "_taskkill_tree", return_value=True
    ) as kill_tree:
        stdio_launch.stop_subprocess_tree(proc, wait_timeout=1)

    kill_tree.assert_called_once_with(4242)
    proc.wait.assert_called_once_with(timeout=1)