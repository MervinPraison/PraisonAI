"""A failed save leaves the MCP, hooks, rule and doc files as they were."""

import io
import os
import stat

import pytest
from praisonaiagents.memory.docs_manager import DocsManager
from praisonaiagents.memory.hooks import HooksManager
from praisonaiagents.memory.mcp_config import MCPConfigManager
from praisonaiagents.memory.rules_manager import RulesManager

posix = pytest.mark.skipif(os.name != "posix", reason="POSIX modes and symlinks")


def _mcp_create(workspace):
    return MCPConfigManager(workspace_path=str(workspace)).create_config("server", "npx")


def _mcp_global(workspace):
    # The user's own folder: a project file may not choose a program, so it does not load.
    return MCPConfigManager(workspace_path=str(workspace), global_mcp_path=str(workspace / "user-mcp"))


def _mcp_create_global(workspace):
    _mcp_global(workspace).create_config("server", "npx", scope="global")


def _mcp_disable(workspace):
    assert _mcp_global(workspace).disable_config("server")


def _hooks(workspace):
    HooksManager(workspace_path=str(workspace)).create_config(timeout=5)


def _rule(workspace):
    RulesManager(workspace_path=str(workspace)).create_rule("style", "text")


def _doc(workspace):
    DocsManager(workspace_path=str(workspace)).create_doc("guide", "text")


# (id, save, path of the file, call that puts the first version there)
WRITERS = [
    ("mcp-create", _mcp_create, ".praisonai/mcp/server.json", _mcp_create),
    ("mcp-disable", _mcp_disable, "user-mcp/server.json", _mcp_create_global),
    ("hooks", _hooks, ".praisonai/hooks.json", _hooks),
    ("rule", _rule, ".praisonai/rules/style.md", _rule),
    ("doc", _doc, ".praisonai/docs/guide.md", _doc),
]


@pytest.fixture(autouse=True)
def _no_files_of_this_machine(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.chdir(tmp_path)


@pytest.fixture(params=WRITERS, ids=[w[0] for w in WRITERS])
def saved(request, tmp_path):
    """A saved file, and the call that saves it again."""
    _, save, relative, first = request.param
    workspace = tmp_path / "project"
    workspace.mkdir()
    first(workspace)
    path = workspace / relative
    assert path.is_file()
    return path, lambda: save(workspace)


def _disk_fills_up(monkeypatch):
    """Every file opened for writing takes a few characters, then fails."""
    real_open = io.open

    def failing_open(file, mode="r", *args, **kwargs):
        handle = real_open(file, mode, *args, **kwargs)
        if "w" in mode:
            real_write = handle.write

            def write(text):
                real_write(text[:3])
                raise OSError(28, "No space left on device")

            handle.write = write
        return handle

    monkeypatch.setattr(io, "open", failing_open)


def test_failed_write_keeps_the_old_file(saved, monkeypatch):
    path, save = saved
    before = path.read_bytes()
    names = sorted(os.listdir(path.parent))

    with monkeypatch.context() as patch:
        _disk_fills_up(patch)
        with pytest.raises(OSError, match="No space left"):
            save()

    assert path.read_bytes() == before
    assert sorted(os.listdir(path.parent)) == names


@posix
def test_mode_is_kept(saved):
    path, save = saved
    path.chmod(0o640)

    save()

    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@posix
def test_symlinked_file_is_written_through(saved):
    path, save = saved
    # Beside the link: a new rule, doc or config may not point out of its folder.
    target = path.with_name("shared")
    path.rename(target)
    target.write_text("{}" if path.suffix == ".json" else "old", encoding="utf-8")
    path.symlink_to(target.name)
    if path.name == "server.json":  # disable_config needs a config to load
        target.write_text('{"name": "server", "command": "npx"}', encoding="utf-8")
    before = target.read_bytes()

    save()

    assert path.is_symlink()
    assert target.read_bytes() != before


@posix
def test_new_file_gets_the_usual_mode(tmp_path):
    ordinary = tmp_path / "ordinary"
    ordinary.write_text("x")

    _rule(tmp_path)

    rule = tmp_path / ".praisonai/rules/style.md"
    assert stat.S_IMODE(rule.stat().st_mode) == stat.S_IMODE(ordinary.stat().st_mode)


@posix
@pytest.mark.skipif(os.name == "posix" and os.geteuid() == 0, reason="root may write any file")
def test_read_only_file_is_refused(saved):
    path, save = saved
    before = path.read_bytes()
    path.chmod(0o444)

    try:
        with pytest.raises(PermissionError):
            save()
    finally:
        path.chmod(0o644)

    assert path.read_bytes() == before
