"""Effective workspace root for ``is_call_denied`` and ``resolve_tool_action``.

When an agent's permission manager defaulted ``workspace_root`` to the process
launch directory (``os.getcwd()``) while its tools or agent workspace operate in
a different configured folder, ``external_dir:`` checks must evaluate paths
against that effective workspace folder — without trusting a model-supplied
``cwd`` argument or weakening an explicitly configured ``workspace_root``.
"""

import functools
import os
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalConfig
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule
from praisonaiagents.permissions.manager import attach_file_permissions
from praisonaiagents.tools.path_safety import start_folder


@pytest.fixture
def env_dirs(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    home.mkdir()
    project.mkdir()
    elsewhere.mkdir()
    (project / "a.txt").write_text("in project")
    (elsewhere / "b.txt").write_text("outside project")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(home / ".praisonai"))
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._policies", [])
    monkeypatch.setattr(
        "praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR",
        str(home / ".praisonai" / "permissions"),
    )
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.delenv("PRAISONAI_WORKSPACE", raising=False)
    monkeypatch.chdir(elsewhere)
    return project, elsewhere


def _workspace_tools(project):
    root = str(project.resolve())

    def execute_command(command: str, cwd: str = None, env: dict = None) -> str:
        """Run a command in the configured workspace."""
        return "ok"

    execute_command.command_folder = functools.partial(start_folder, root)

    def write_file(filepath: str, content: str) -> bool:
        """Write a file inside the configured workspace."""
        return True

    write_file.read_root = lambda: root
    return [execute_command, write_file]


def test_is_call_denied_uses_command_workspace_for_defaulted_root(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(
        name="Worker",
        instructions="x",
        approval=ApprovalConfig(permissions={"external_dir:*": "deny"}),
        tools=_workspace_tools(project),
    )

    assert agent._check_permission_manager_deny("execute_command", {"command": "cat a.txt"}) is None
    assert agent._check_permission_manager_deny(
        "execute_command", {"command": f"cat {project.resolve()}/a.txt"}
    ) is None
    # Launch folder is outside the configured workspace and must be denied.
    assert agent._check_permission_manager_deny(
        "execute_command", {"command": f"cat {elsewhere.resolve()}/b.txt"}
    )["permission_denied"] is True


def test_model_supplied_cwd_cannot_widen_effective_workspace_root(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(
        name="Worker",
        instructions="x",
        approval=ApprovalConfig(permissions={"external_dir:*": "deny"}),
        tools=_workspace_tools(project),
    )

    assert agent._check_permission_manager_deny(
        "execute_command", {"command": "cat b.txt", "cwd": str(elsewhere.resolve())}
    )["permission_denied"] is True
    assert agent._check_permission_manager_deny(
        "execute_command", {"command": "cat hosts", "cwd": "/etc"}
    )["permission_denied"] is True


def test_attach_file_permissions_uses_effective_workspace_for_external_dir_deny(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(name="Worker", instructions="x", tools=_workspace_tools(project))
    attach_file_permissions(
        agent,
        {"permissions": {f"external_dir:{elsewhere.resolve()}/*": "deny"}},
        {},
    )

    assert agent._check_permission_manager_deny("execute_command", {"command": "cat a.txt"}) is None
    assert agent._check_permission_manager_deny(
        "execute_command", {"command": f"cat {elsewhere.resolve()}/b.txt"}
    )["permission_denied"] is True


def test_resolve_tool_action_uses_command_workspace_and_checks_cwd(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(
        name="Worker",
        instructions="x",
        approval=ApprovalConfig(permissions={"bash:cat *": "allow", "external_dir:*": "ask"}),
        tools=_workspace_tools(project),
    )

    assert agent._own_rule_restriction("execute_command", {"command": "cat a.txt"}) is None
    assert agent._own_rule_restriction(
        "execute_command", {"command": f"cat {project.resolve()}/a.txt"}
    ) is None
    assert agent._own_rule_restriction(
        "execute_command", {"command": f"cat {elsewhere.resolve()}/b.txt"}
    ) == PermissionAction.ASK
    assert agent._own_rule_restriction(
        "execute_command", {"command": "cat a.txt", "cwd": str(elsewhere.resolve())}
    ) == PermissionAction.ASK


def test_file_tool_boundary_uses_effective_workspace_for_defaulted_root(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(
        name="Worker",
        instructions="x",
        approval=ApprovalConfig(permissions={"external_dir:*": "deny"}),
        tools=_workspace_tools(project),
    )

    assert agent._check_permission_manager_deny(
        "write_file", {"filepath": "new.txt", "content": "ok"}
    ) is None
    assert agent._check_permission_manager_deny(
        "write_file", {"filepath": str(elsewhere.resolve() / "escape.txt"), "content": "no"}
    )["permission_denied"] is True


def test_explicit_workspace_root_is_never_widened_by_tool_workspace(env_dirs, tmp_path):
    project, elsewhere = env_dirs
    manager = PermissionManager(
        storage_dir=str(tmp_path / "rules"),
        workspace_root=str(elsewhere.resolve()),
    )
    manager.add_rule(PermissionRule(pattern="external_dir:*", action=PermissionAction.DENY))
    agent = Agent(name="Worker", instructions="x", tools=_workspace_tools(project))
    agent._permission_manager = manager

    assert agent._check_permission_manager_deny(
        "execute_command", {"command": "cat a.txt"}
    )["permission_denied"] is True
    assert agent._check_permission_manager_deny(
        "write_file", {"filepath": "new.txt", "content": "no"}
    )["permission_denied"] is True


def test_attach_file_permissions_honours_agent_workspace_root(env_dirs):
    project, elsewhere = env_dirs
    agent = Agent(name="Worker", instructions="x")
    agent._workspace = SimpleNamespace(root=project)
    attach_file_permissions(agent, {"permissions": {"external_dir:*": "deny"}}, {})

    assert agent._permission_manager.workspace_root == os.path.realpath(str(project))
    assert agent._permission_manager.check(f"bash:cat {project.resolve()}/a.txt").action != PermissionAction.DENY
    assert agent._permission_manager.check(f"bash:cat {elsewhere.resolve()}/b.txt").action == PermissionAction.DENY
