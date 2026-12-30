"""A folder that does not exist here may exist where the command runs, such as in a compute."""

import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.permissions import PermissionManager


def execute_command(command: str, cwd: str = None) -> str:
    """Run a command somewhere else."""
    return "ran"


@pytest.fixture
def denied(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    away = tmp_path / "away"

    def check(cwd, pattern, **more):
        manager = PermissionManager(storage_dir=str(tmp_path / "saved"), workspace_root=str(tmp_path / "work"))
        manager.load_rules_from_config({pattern.format(away=away, home=home): "deny"})
        agent = Agent(name="a", instructions="x", tools=[execute_command])
        agent._permission_manager = manager
        call = {"command": "ls", "cwd": cwd.format(away=away), **more}
        return agent._check_permission_manager_deny("execute_command", call) is not None

    return check


@pytest.mark.parametrize("cwd", ["{away}", "{away}/x/..", "$PLACE"])
def test_a_rule_about_the_folder_holds(denied, tmp_path, cwd):
    away = str(tmp_path / "away")
    assert not os.path.exists(away)
    assert denied(cwd, "external_dir:{away}/*", env={"PLACE": away})


def test_the_folder_a_local_command_falls_back_to_counts_as_well(denied):
    assert denied("{away}", "external_dir:{home}/*")


def test_other_missing_folders_stay_open(denied):
    assert not denied("{away}2", "external_dir:{away}/*")
