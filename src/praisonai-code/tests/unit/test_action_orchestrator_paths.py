"""Action Orchestrator file steps stay inside the workspace."""

import asyncio
import os
import sys
from types import SimpleNamespace

import pytest

from praisonai_code.cli.features import action_orchestrator as ao

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="symlink fixture needs POSIX")

ESCAPES = ["../workspace-sib/pwned.txt", "../outside/pwned.txt", "link/pwned.txt"]


@pytest.fixture
def setup(tmp_path):
    ws = tmp_path / "workspace"
    ws.mkdir()
    (ws / "keep.txt").write_text("keep")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim.txt").write_text("victim")
    os.symlink(outside, ws / "link")
    orch = ao.ActionOrchestrator(SimpleNamespace(config=SimpleNamespace(workspace=str(ws))))
    return orch, tmp_path


def _run(orch, action, target="", **params):
    step = ao.ActionStep(id="s", action_type=action, description="d", target=target, params=params)
    return asyncio.run(orch._apply_step(step))


@pytest.mark.parametrize("target", ESCAPES)
def test_create_and_rename_refuse_escape(setup, target):
    orch, tmp = setup
    with pytest.raises(ValueError):
        _run(orch, ao.ActionType.FILE_CREATE, target, content="x")
    with pytest.raises(ValueError):
        _run(orch, ao.ActionType.FILE_RENAME, source="keep.txt", dest=target)
    assert not list(tmp.glob("*/pwned.txt"))
    assert (tmp / "workspace" / "keep.txt").exists()


@pytest.mark.parametrize("target", ["../outside/victim.txt", "link/victim.txt"])
def test_edit_and_delete_refuse_escape(setup, target):
    orch, tmp = setup
    with pytest.raises(ValueError):
        _run(orch, ao.ActionType.FILE_EDIT, target, new_content="pwned")
    with pytest.raises(ValueError):
        _run(orch, ao.ActionType.FILE_DELETE, target)
    assert (tmp / "outside" / "victim.txt").read_text() == "victim"


def test_inside_paths_still_work(setup):
    orch, tmp = setup
    _run(orch, ao.ActionType.FILE_CREATE, "sub/new.txt", content="hi")
    assert (tmp / "workspace" / "sub" / "new.txt").read_text() == "hi"


@pytest.mark.parametrize("prompt, target", [
    ("create file README.md", "README.md"),
    ("Edit file src/App.tsx", "src/App.tsx"),
    ("delete file docs/CHANGELOG.md", "docs/CHANGELOG.md"),
    ("run command: ls -A README.md", "ls -A README.md"),
])
def test_plan_keeps_the_case_of_the_target(setup, prompt, target):
    orch, _ = setup
    orch.runtime.config.approval_mode = "auto"
    plan = asyncio.run(orch._create_fallback_plan(prompt, "p")).plan
    assert plan.steps[0].target == target


def test_file_tools_act_on_the_path_they_were_given(tmp_path):
    """Words, spaces and capitals in a path never select another file or action."""
    from praisonai_code.cli.features.agent_tools import create_agent_centric_tools
    from praisonai_code.cli.features.interactive_runtime import InteractiveRuntime, RuntimeConfig

    tools = {tool.__name__: tool for tool in create_agent_centric_tools(InteractiveRuntime(
        RuntimeConfig(workspace=str(tmp_path), lsp_enabled=False, approval_mode="auto")))}
    names = {"README.md", "Makefile", "my notes.txt", "create_user.py", "CHANGELOG.md"}
    for name in names:
        tools["acp_create_file"](name, "old")
    assert {path.name for path in tmp_path.iterdir()} == names
    for name in names:
        tools["acp_edit_file"](name, "new")
        assert (tmp_path / name).read_text() == "new"
        tools["acp_delete_file"](name)
        assert not (tmp_path / name).exists()
    assert not list(tmp_path.iterdir())
