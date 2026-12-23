"""Shell rules and the executor agree on which path a command names."""

import asyncio
import types

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.tool_execution import ToolExecutionMixin
from praisonaiagents.permissions import (
    PermissionAction,
    PermissionManager,
    PermissionRule,
)
from praisonaiagents.tools.shell_tools import execute_command

ALLOW, DENY = PermissionAction.ALLOW, PermissionAction.DENY


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A home and a workspace; the process runs in the workspace."""
    home, ws, outside = tmp_path / "home", tmp_path / "ws", tmp_path / "outside"
    for folder in (home / "private", ws / "sub", outside):
        folder.mkdir(parents=True)
    (home / "private" / "note").write_text("PRIVATE")
    (home / "public").write_text("PUBLIC")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praison"))
    monkeypatch.chdir(ws)

    def manager(*rules, workspace=False):
        pm = PermissionManager(
            storage_dir=str(tmp_path / "perm"),
            workspace_root=str(ws) if workspace else None,
        )
        for pattern, action, *priority in rules:
            pm.add_rule(PermissionRule(
                pattern=pattern, action=action, priority=priority[0] if priority else 0,
            ))
        return pm

    return types.SimpleNamespace(home=str(home), ws=str(ws), outside=str(outside), manager=manager)


def denied(pm, tool="execute_command", **arguments):
    agent = types.SimpleNamespace(_permission_manager=pm, name="assistant")
    return ToolExecutionMixin._check_permission_manager_deny(agent, tool, arguments) is not None


SPELLINGS = [
    "cat {home}/private/note",
    "cat ~/private/note",
    "cat $HOME/private/note",
    "cat ${{HOME}}/private/note",
    'cat "$HOME"/private/note',
    "cat {home}//private/note",
    "cat /{home}/private/note",
    "cat {home}/./private/note",
    "cat {home}/x/../private/note",
    "ls && cat ~/private/note",
]


@pytest.mark.parametrize("rule", ["{home}/private/*", "~/private/*", "$HOME/private/*"])
@pytest.mark.parametrize("command", SPELLINGS)
def test_deny_rule_covers_every_spelling_of_the_path(box, rule, command):
    pm = box.manager((f"bash:cat {rule.format(home=box.home)}", DENY))
    assert pm.check("bash:" + command.format(home=box.home)).action == DENY


def test_write_and_flag_paths_are_resolved(box):
    pm = box.manager(
        (f"write:{box.home}/private/*", DENY),
        (f"bash:tool --in={box.home}/private/*", DENY),
    )
    assert pm.check("bash:echo x > $HOME/private/note").action == DENY
    assert pm.check("bash:tool --in=$HOME//private/note").action == DENY


def test_gate_reads_the_command_the_executor_runs(box):
    pm = box.manager((f"bash:cat {box.home}/private/*", DENY))
    folder = box.home + "/private"
    assert denied(pm, command='"cat ~/private/note"')
    assert denied(pm, Command="cat ~/private/note")
    assert denied(pm, command="cat $DIR/note", env={"DIR": folder})
    assert denied(pm, command="cat $DIR/note", env='{"DIR": "%s"}' % folder)
    assert not denied(pm, command="cat $DIR/note", env={"DIR": box.outside})


def test_variables_are_checked_against_the_workspace(box):
    pm = box.manager(("external_dir:*", DENY), workspace=True)
    assert pm.check("bash:cat $HOME/public").action == DENY
    for command in ("echo $PATH", "echo $UNKNOWN", "awk -F/ '{print $NF}' sub/f", "cat f"):
        assert pm.check("bash:" + command).action != DENY, command


@pytest.mark.parametrize("rules, command", [
    # The same path, allowed at a higher priority in either spelling.
    ([("bash:cat ~/private/note", ALLOW, 5), ("bash:cat {home}/private/*", DENY)], "cat ~/private/note"),
    ([("bash:cat ~/private/n*", ALLOW, 5), ("bash:cat {home}/private/*", DENY)], "cat $HOME/private/note"),
    ([("bash:cat ./secret/a", ALLOW, 5), ("bash:cat secret/*", DENY)], "cat ./secret/a"),
    # A local script is not the PATH command of the same name.
    ([("bash:rm *", DENY)], "./rm x"),
    ([("bash:./rm *", DENY)], "rm x"),
    # ``./*`` does not widen to every argument.
    ([("bash:rm -rf ./*", DENY)], "rm -rf build"),
    # Relative paths, URLs and quoted text keep their spelling.
    ([("bash:rm /*", DENY)], "rm ./build/x"),
    ([("bash:curl https:/x*", DENY)], "curl https://x/a"),
    ([("bash:* / *", DENY)], 'git commit -m "fix // path and $HOME"'),
])
def test_unrelated_commands_are_not_refused(box, rules, command):
    pm = box.manager(*[(p.format(home=box.home), *rest) for p, *rest in rules])
    assert pm.check("bash:" + command).action != DENY


def test_higher_allow_for_a_folder_does_not_cover_another_path(box):
    pm = box.manager(("bash:cat ./*", ALLOW, 5), (f"bash:cat {box.home}/private/*", DENY))
    assert pm.check("bash:cat ~/private/note").action == DENY


def test_acp_cwd_is_relative_to_the_workspace_not_the_process(box, monkeypatch):
    monkeypatch.chdir(box.outside)
    pm = box.manager(("external_dir:*", DENY), workspace=True)
    assert not denied(pm, tool="acp_execute_command", command="ls", cwd="sub")
    assert denied(pm, command="ls", cwd=box.outside)
    assert not denied(pm, command="ls", cwd=box.ws)


@pytest.mark.parametrize("is_async", [False, True])
def test_agent_tool_call(box, is_async):
    agent = Agent(name="a", instructions="x", tools=[execute_command], approval=True)
    agent._permission_manager = box.manager(
        (f"bash:cat {box.home}/private/*", DENY), ("external_dir:" + box.outside + "/*", DENY),
        workspace=True,
    )

    def run(**arguments):
        if is_async:
            return asyncio.run(agent.execute_tool_async("execute_command", arguments))
        return agent.execute_tool("execute_command", arguments)

    for command in ("cat $HOME/private/note", f"cat {box.home}//private/note", "cat ~/private/note"):
        result = run(command=command)
        assert result.get("permission_denied"), command
        assert "PRIVATE" not in str(result)
    assert run(command="pwd", cwd=box.outside).get("permission_denied")
    assert "PUBLIC" in str(run(command="cat $HOME/public"))
    assert run(command="pwd", cwd="sub")["stdout"].strip().endswith("sub")
