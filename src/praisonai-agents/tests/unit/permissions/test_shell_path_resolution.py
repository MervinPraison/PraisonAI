"""Shell rules and the executor agree on which path a command names."""

import asyncio
import os
import tempfile
import types
from pathlib import Path

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.tool_execution import ToolExecutionMixin
from praisonaiagents.permissions import (
    PermissionAction,
    PermissionManager,
    PermissionResult,
    PermissionRule,
    PersistentApproval,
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
            # Rules are saved, so each manager needs a folder of its own.
            storage_dir=tempfile.mkdtemp(dir=tmp_path),
            workspace_root=str(ws) if workspace else None,
        )
        for pattern, action, *priority in rules:
            pm.add_rule(PermissionRule(
                pattern=pattern, action=action, priority=priority[0] if priority else 0,
            ))
        return pm

    return types.SimpleNamespace(home=str(home), ws=str(ws), outside=str(outside), manager=manager)


def denied(pm, tool="execute_command", **arguments):
    agent = types.SimpleNamespace(_permission_manager=pm, _deny_manager=lambda: pm, name="assistant")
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
    ([("bash:rm /*", DENY)], "rm ./x sub/../y"),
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


@pytest.fixture
def linked(box):
    """``ws/link`` and ``ws/sub/up`` point to ``outside/deep``."""
    outside = Path(box.outside)
    (outside / "deep").mkdir()
    (outside / "secret").write_text("SECRET")
    for link in ("link", "sub/up"):
        try:
            (Path(box.ws) / link).symlink_to(outside / "deep", target_is_directory=True)
        except OSError:
            pytest.skip("symlinks are not available")
    return box


def test_a_deny_as_written_beats_a_higher_allow_for_the_resolved_path(box):
    pm = box.manager(
        ("bash:cat ~/private/*", DENY), (f"bash:cat {box.home}/private/*", ALLOW, 10),
    )
    assert pm.check("bash:cat ~/private/note").action == DENY
    assert pm.check(f"bash:cat {box.home}/private/note").action == ALLOW


@pytest.mark.parametrize("path", ["{ws}/link/../secret", "link/../secret", "./link/.././secret"])
def test_link_dotdot_is_judged_as_text_and_as_the_os_opens_it(linked, path):
    path = path.format(ws=linked.ws)
    command = "cat " + path
    with open(path) as f:
        assert f.read() == "SECRET"  # what the command would print
    for rule in (f"{linked.outside}/*", f"{linked.outside}/secret", f"{linked.ws}/link/../secret"):
        assert linked.manager((f"bash:cat {rule}", DENY)).check("bash:" + command).action == DENY


def test_link_dotdot_keeps_the_deny_on_the_folded_text(linked):
    pm = linked.manager((f"bash:cat {linked.ws}/secret", DENY))
    assert pm.check(f"bash:cat {linked.ws}/link/../secret").action == DENY


def test_link_dotdot_in_writes_and_variables(linked, monkeypatch):
    monkeypatch.setenv("HOME", linked.ws)
    pm = linked.manager((f"write:{linked.outside}/*", DENY))
    assert pm.check("bash:echo x > link/../secret").action == DENY
    pm = linked.manager(("external_dir:*", DENY), workspace=True)
    assert pm.check("bash:cat $HOME/link/../secret").action == DENY
    assert pm.check("bash:cat $HOME/sub/../secret").action != DENY


def test_deny_rule_through_a_symlinked_folder_covers_link_dotdot(linked):
    alias = Path(linked.ws).parent / "alias"
    alias.symlink_to(linked.outside, target_is_directory=True)
    pm = linked.manager((f"bash:cat {alias}/*", DENY))
    assert pm.check("bash:cat link/../secret").action == DENY


def test_link_dotdot_starts_from_the_directory_the_command_runs_in(linked):
    pm = linked.manager((f"bash:cat {linked.outside}/*", DENY))
    assert denied(pm, command="cat up/../secret", cwd="sub")
    assert not denied(pm, command="cat up/../secret")
    assert not denied(pm, command="cat link/../secret", cwd="sub")


def test_cwd_boundary_follows_links_before_dotdot(linked):
    pm = linked.manager(("external_dir:*", DENY), workspace=True)
    for cwd in ("link/..", f"{linked.ws}/link/.."):
        with open(f"{cwd}/secret") as f:
            assert f.read() == "SECRET"  # the command would start in ``outside``
        assert denied(pm, command="cat secret", cwd=cwd)
    assert not denied(pm, command="ls", cwd="sub/..")


@pytest.mark.parametrize("command, cwd, refused", [
    # Relative paths start from the directory the command runs in.
    ("cat ../note", "sub", False),
    ("cat $UP/note", "sub", False),
    ("echo x > ../note", "sub", False),
    ("cat ../../outside/secret", "sub", True),
    ("cat $UP/../outside/secret", "sub", True),
    ("echo x > ../../outside/new", "sub", True),
    ("cat up/f", "sub", True),
    ("cat $HERE/up/f", "sub", True),
    # Absolute and home paths do not depend on it.
    ("cat {ws}/note", "sub", False),
    ("cat {outside}/secret", "sub", True),
    ("cat ~/public", "sub", True),
    # Without one, they start from the workspace.
    ("cat sub/../note", None, False),
    ("cat ../note", None, True),
    ("cat up/f", None, False),
    ("cat sub/up/f", None, True),
])
def test_workspace_check_starts_from_the_run_directory(linked, monkeypatch, command, cwd, refused):
    monkeypatch.setenv("UP", "..")
    monkeypatch.setenv("HERE", ".")
    monkeypatch.setenv("PRAISONAI_SHELL_ENV_ALLOWLIST", "UP,HERE")
    pm = linked.manager(("bash:*", ALLOW), ("write:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    command = command.format(ws=linked.ws, outside=linked.outside)
    if not cwd:
        assert (pm.check("bash:" + command).action == DENY) is refused
        assert pm.is_denied("bash:" + command) is refused
    assert denied(pm, command=command, **({"cwd": cwd} if cwd else {})) is refused


@pytest.mark.parametrize("is_async", [False, True])
def test_agent_reads_up_from_a_subfolder(linked, is_async):
    (Path(linked.ws) / "note").write_text("INSIDE")
    (Path(linked.outside) / "deep" / "f").write_text("OUTSIDE")
    agent = Agent(name="a", instructions="x", tools=[execute_command], approval=True)
    agent._permission_manager = linked.manager(("external_dir:*", DENY), workspace=True)

    def run(command):
        arguments = {"command": command, "cwd": "sub"}
        if is_async:
            return asyncio.run(agent.execute_tool_async("execute_command", arguments))
        return agent.execute_tool("execute_command", arguments)

    assert run("cat ../note")["stdout"].strip() == "INSIDE"
    for command in ("cat ../../outside/secret", "cat up/f"):
        assert run(command).get("permission_denied"), command


def test_home_run_directory_is_expanded(linked):
    (Path(linked.home) / "link").symlink_to(Path(linked.outside) / "deep", target_is_directory=True)
    pm = linked.manager((f"bash:cat {linked.outside}/*", DENY))
    assert denied(pm, command="cat link/../secret", cwd="~")
    pm = linked.manager(("external_dir:*", DENY), workspace=True)
    assert denied(pm, command="cat ./public", cwd="~")


def test_last_cwd_spelling_wins_in_the_order_dispatch_reads_them(box):
    pm = box.manager(("external_dir:*", DENY), workspace=True)
    assert denied(pm, command="cat f", **{"cwd": box.outside, "CWD": box.ws, "cwd ": box.outside})
    assert not denied(pm, command="cat f", **{"cwd": box.ws, "CWD": box.outside, "cwd ": box.ws})


@pytest.mark.parametrize("arguments", [
    {"command": "cat {outside}/note", "cwd": "{outside}"},
    {"command": "cat $DIR/note", "env": {"DIR": "{outside}"}},
    {"command": "ls", "cwd": "{outside}"},
])
def test_one_time_grant_covers_one_call(box, arguments):
    def fill(value):
        if isinstance(value, dict):
            return {k: fill(v) for k, v in value.items()}
        return value.format(outside=box.outside)

    pm = box.manager(("bash:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    pm.approve(f"external_dir:{box.outside}/*", True, scope="once")
    assert not denied(pm, **fill(arguments))
    assert denied(pm, **fill(arguments))


def test_one_time_grant_is_not_stretched_within_a_command(box):
    pm = box.manager(("external_dir:*", DENY), workspace=True)
    pm.approve(f"external_dir:{box.outside}/*", True, scope="once")
    assert denied(pm, command=f"cat {box.outside}/a {box.outside}/b")


def test_variables_come_from_the_call(box):
    pm = box.manager((f"bash:cat {box.home}/private/*", DENY))
    assert not denied(pm, command="cat $HOME/private/note", env={"HOME": box.outside})
    assert denied(pm, command="cat $HOME/note", env={"HOME": box.home + "/private"})
    # ``~`` is expanded by the executor, but by the shell inside ``sh -c``.
    assert denied(pm, command="cat ~/private/note", env={"HOME": box.outside})
    assert denied(pm, command="sh -c 'cat ~/note'", env={"HOME": box.home + "/private"})


def test_a_path_list_from_the_call_is_not_a_path(box):
    pm = box.manager(("bash:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    for command in ("echo $PATH", "sh -c 'echo $PATH'"):
        assert not denied(pm, command=command, env={"PATH": "/usr/bin:/bin"})
    # Other values are judged as the text they stand for.
    for value in (f"{box.outside}/note", f"cat {box.outside}/note", f"{box.outside}/run;x:/y"):
        assert denied(pm, command="sh -c 'cat $A; $A'", env={"A": value}), value


def test_only_a_nested_shell_reads_home_from_the_call(box, monkeypatch):
    monkeypatch.setenv("HOME", box.ws)
    pm = box.manager(("bash:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    env = {"HOME": box.outside}
    for command in ("grep bash ~/notes", "cat ~/notes", "bash ~/run.sh"):  # expanded by the executor
        assert not denied(pm, command=command, env=env), command
    for command in ("bash -c 'cat ~/notes'", "sudo sh -c \"ls; cat ~/notes\""):
        assert denied(pm, command=command, env=env), command


@pytest.mark.parametrize("rule", ["$HOME/private/*", "~/private/*"])
def test_call_variables_do_not_move_a_rule(box, rule):
    pm = box.manager((f"bash:cat {rule}", DENY))
    assert denied(pm, command=f"cat {box.home}/private/note", env={"HOME": box.outside})


@pytest.mark.parametrize("command, cwd, refused", [
    # Later paths start from where the command has moved to.
    ("sh -c 'cd ..; cat ../outside/secret'", "sub", True),
    ("sh -c 'cd .. && echo x > ../outside/new'", "sub", True),
    ("sh -c '{{ cd ..; cat ../outside/secret; }}'", "sub", True),
    ("sh -c 'if true; then builtin cd ..; fi; cat ../outside/secret'", "sub", True),
    ("sh -c 'eval \"cd ..\"; cat ../outside/secret'", "sub", True),
    ("sh -c 'for i in 1 2; do cat ../outside/secret; cd ..; done'", "sub", True),
    ("sh -c 'f() {{ cat ../outside/secret; }}; cd ..; f'", "sub", True),
    ("sh -c 'cd $UP; cat ../outside/secret'", "sub", True),
    ("env -C .. cat ../outside/secret", "sub", True),
    ("git -C .. diff --no-index f ../outside/secret", "sub", True),
    ("sh -c 'cd sub; cat up/f'", None, True),
    # The move itself may leave the workspace.
    ("sh -c 'cd link; cat f'", None, True),
    ("sh -c 'cd; cat public'", None, True),
    ("sh -c 'cd \"$(cat where)\"; cat f'", None, True),
    # A move that failed leaves the command where it was.
    ("sh -c 'cd missing; cat ../f'", None, True),
    # Any option, before or after the path, or a plain argument may name the directory.
    ("unshare -w .. cat ../outside/secret", "sub", True),
    ("unshare -w.. cat ../outside/secret", "sub", True),
    ("tool --cwd=.. --in ../outside/secret", "sub", True),
    ("npm --prefix .. exec cat ../outside/secret", "sub", True),
    ("in-dir .. cat ../outside/secret", "sub", True),
    ("tool --in=../outside/secret --workdir ..", "sub", True),
    ("env -C '.'. cat ../outside/secret", "sub", True),
    ("env -C 'a b' cat ../../outside/secret", None, True),
    ("sh -c 'cd \"a b\"; cat ./up/secret'", None, True),
    # A redirect may touch the directory, and a path may be part of a word.
    ("sh -c 'cd ..>f; head ../outside/secret'", "sub", True),
    ("sh -c 'ls `cd ..; ls ../outside/secret`'", "sub", True),
    ("find . -type f -exec bash -c 'cd ..; head ../outside/secret' \\;", "sub", True),
    ("sh -c 'cd ..; head<../outside/secret'", "sub", True),
    ("sh -c 'cd ..; dd if=../outside/secret'", "sub", True),
    ("sh -c 'cd ..; head < ../outside/secret'", "sub", True),
    ("sh -c 'cd ..; A=../outside/secret tool'", "sub", True),
    ("sh -c 'f() {{ cd ..; }}; f; f; ls ../secret'", "sub/deep/er", True),
    ("sh -c 'HOME=/x; cd; cat f'", None, True),
    # Moves inside the workspace are fine.
    ("dd if=../note", "sub", False),
    ("sort < ../note", "sub", False),
    ("A=../note tool", "sub", False),
    ("python -c \"print(open('../note').read())\"", "sub", False),
    ("git commit -m 'a (b) and (../../c)'", "sub", False),
    ("HOME=/x make -C sub", None, False),
    ("CDPATH= cd sub && ls", None, False),
    ("cd sub && ls", None, False),
    ("cd sub && cat ./f", None, False),
    ("sh -c 'cd sub; ls; cd -'", None, False),
    ("sh -c 'cd .. && ls'", "sub", False),
    ("sh -c 'cd ../sub && cat ./f'", "sub", False),
    ("git -C .. status", "sub", False),
    ("make -C sub", None, False),
    ("npm --prefix sub test", None, False),
    ("git -C sub status", None, False),
    ("cd 'a b' && cat ./f", None, False),
    # Not a move.
    ("git commit -m 'cd /tmp and .. first'", None, False),
    ("cp ./f 'a b'", None, False),
    ("ruff check --check *.py", None, False),
    ("git commit -m 'say cd .. here'", "sub", False),
    ("grep -C 3 word ../note", "sub", False),
])
def test_workspace_check_follows_directory_changes(linked, command, cwd, refused):
    (Path(linked.ws) / "a b").mkdir()
    (Path(linked.ws) / "sub/deep/er").mkdir(parents=True)
    (Path(linked.ws) / "a b" / "up").symlink_to(linked.outside, target_is_directory=True)
    pm = linked.manager(("bash:*", ALLOW), ("write:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    arguments = {"command": command.format(), "env": {"UP": ".."}, **({"cwd": cwd} if cwd else {})}
    assert denied(pm, **arguments) is refused


def test_link_dotdot_starts_from_the_directory_moved_to(linked):
    pm = linked.manager((f"bash:cat {linked.outside}/*", DENY))
    assert denied(pm, command="sh -c 'cd sub; cat up/../secret'")


class CheckOverride(PermissionManager):
    def check(self, target, agent_name=None):
        if "blocked" in target:
            return PermissionResult(action=DENY, target=target)
        return super().check(target, agent_name)


class IsDeniedOverride(PermissionManager):
    def is_denied(self, tool_name, agent_name=None):
        return "blocked" in tool_name or super().is_denied(tool_name, agent_name)


class BrokenOverride(PermissionManager):
    def check(self, target):
        return super().check(target)


@pytest.mark.parametrize("kind", [CheckOverride, IsDeniedOverride])
def test_overridden_methods_keep_deciding(linked, tmp_path, kind):
    pm = kind(storage_dir=str(tmp_path / "own"), workspace_root=linked.ws)
    pm.add_rule(PermissionRule(pattern="external_dir:*", action=DENY))
    for extra in ({}, {"cwd": "sub"}, {"env": {"A": "b"}}):
        assert denied(pm, command="echo blocked", **extra)
        assert not denied(pm, command="echo fine", **extra)
    # The run directory still reaches the built-in check.
    assert denied(pm, command="cat up/f", cwd="sub")
    assert not denied(pm, command="cat up/f")


def test_a_check_that_cannot_be_called_refuses(tmp_path):
    pm = BrokenOverride(storage_dir=str(tmp_path / "own"))
    assert pm.is_denied("execute_command")
    assert denied(pm, command="ls")


def test_a_manager_with_only_is_denied_still_works():
    pm = types.SimpleNamespace(is_denied=lambda tool, agent=None: tool == "bash:ls")
    assert denied(pm, command="ls", cwd=".")
    assert not denied(pm, command="pwd", cwd=".")


@pytest.mark.parametrize("rules, workspace, builds", [
    ([], False, 0), ([("bash:cat ~/private/*", DENY)], False, 1), ([("external_dir:*", DENY)], True, 1),
])
def test_the_environment_is_read_at_most_once(box, monkeypatch, rules, workspace, builds):
    from praisonaiagents.permissions import command_parser
    from praisonaiagents.tools import shell_tools

    calls = []
    build = shell_tools._build_subprocess_env
    monkeypatch.setattr(shell_tools, "_build_subprocess_env", lambda *a: calls.append(a) or build(*a))
    if not rules:  # nothing to match, so the command is not even parsed
        monkeypatch.setattr(command_parser, "parse_command", None)
        monkeypatch.setattr(command_parser, "has_parse_error", None)
    pm = box.manager(*rules, workspace=workspace)
    assert pm.check("bash:cat $HOME/x ~/y ../z && cd ..").action in (PermissionAction.ASK, DENY)
    assert len(calls) == builds


def test_moving_outside_asks_when_no_rule_covers_it(linked):
    pm = linked.manager(("bash:*", ALLOW), workspace=True)
    assert pm.check("bash:cd link && ls").action == PermissionAction.ASK
    assert pm.check("bash:cd sub && ls").action == ALLOW
    pm.approve(f"external_dir:{linked.outside}/*", True, scope="once")
    assert pm.check(f"bash:cd {linked.outside}/deep && ls").action == ALLOW


def test_a_read_keeps_its_one_time_grants_until_its_paths_are_resolved(box):
    pm = box.manager(("external_dir:*", DENY), workspace=True)
    pm.approve(f"external_dir:{box.outside}/*", True, scope="once")
    target = f"write:{box.outside}/a"
    assert not pm.is_call_denied([target], consume=False)
    assert not pm.is_call_denied([target])
    assert pm.is_call_denied([target])


def test_consume_keyword_of_is_denied(box):
    pm = box.manager(("tool_x", DENY))
    pm.approve("tool_x", True, scope="once")
    assert not pm.is_denied("tool_x", consume=False)
    assert not pm.is_denied("tool_x")
    assert pm.is_denied("tool_x")


@pytest.mark.parametrize("words, refused", [
    ("sh -c '{cds}; cat ./f'", True),  # more moves than are followed
    ("ls {names}", False),
    ("ls {names} {files}", False),
])
def test_the_work_for_many_directories_is_bounded(box, monkeypatch, words, refused):
    from praisonaiagents.permissions import manager as module

    def calls(count):
        names = [f"{box.ws}/d{i}" for i in range(count)]
        for name in names:
            Path(name).mkdir(exist_ok=True)
        command = words.format(
            cds="; ".join(f"cd {n}" for n in names), names=" ".join(names),
            files=" ".join(f"{n}/f" for n in names),
        )
        seen = []
        with monkeypatch.context() as patch:
            real, target = module._real, PermissionManager._external_dir_target
            patch.setattr(module, "_real", lambda path: seen.append(path) or real(path))
            patch.setattr(
                PermissionManager, "_external_dir_target",
                lambda self, *args: seen.append(args) or target(self, *args),
            )
            assert denied(pm, command=command) is refused
        return len(seen)

    pm = box.manager(("bash:*", ALLOW), ("external_dir:*", DENY), workspace=True)
    few, many = calls(50), calls(200)
    assert many <= 4 * few


@pytest.mark.parametrize("workspace", [False, True])
def test_rules_are_not_spelled_again_for_every_check(box, monkeypatch, workspace):
    from praisonaiagents.permissions import manager as module

    pm = box.manager(("bash:*", ALLOW), workspace=workspace)
    pm._rules[:0] = [
        PermissionRule(pattern=f"{kind}/d{i}/*", action=DENY)
        for i in range(50) for kind in ("bash:cat ~", "bash:cat $HOME", "write:.", "bash:rm /x")
    ]
    pm.check("bash:cat sub/a")
    seen = []
    real = module._resolve_shell_words
    monkeypatch.setattr(module, "_resolve_shell_words", lambda *args: seen.append(args) or real(*args))
    assert pm.check("bash:cat sub/b").action == ALLOW
    assert pm.check("bash:cat ~/d7/x").action == DENY
    assert len(seen) < 10


def test_a_spelled_rule_follows_its_surroundings(box, monkeypatch):
    pm = box.manager(("bash:cat ~/private/*", DENY), ("bash:cat $HOME/private/*", DENY))
    rule, other = pm._rules
    first, second = f"bash:cat {box.home}/private/note", f"bash:cat {box.outside}/private/note"
    for home, yes, no in [(box.home, first, second), (box.outside, second, first)] * 2:
        monkeypatch.setenv("HOME", home)
        monkeypatch.setenv("USERPROFILE", home)
        for enabled in (rule, other):
            rule.enabled, other.enabled = enabled is rule, enabled is other
            assert pm.check(yes).action == DENY
            assert pm.check(no).action != DENY
    rule.enabled, rule.pattern = True, "bash:cat ~/public"  # changed in place
    assert pm.check("bash:cat $HOME/public").action == DENY
    rule.action = ALLOW
    assert pm.check("bash:cat $HOME/public").action != DENY
    pm.remove_rule(other.id)
    assert pm.check(second).action != DENY


def test_a_kept_spelling_belongs_to_the_home_it_was_asked_for(box, monkeypatch):
    from praisonaiagents.permissions import manager as module

    for name in ("HOME", "USERPROFILE"):  # changed by another thread meanwhile
        monkeypatch.setenv(name, box.outside)
    module._respell_cached.cache_clear()
    for pattern, expected in [("~/a", "/a"), ("~", ""), ("--f=~/a/../b", None), ("x~/a", None)]:
        spelled = module._respell_cached(f"bash:cat {pattern}", box.home, ())
        assert box.outside not in spelled
        if expected is not None:
            assert spelled == f"bash:cat {box.home}{expected}"


def test_kept_spellings_hold_only_the_variables_that_rules_name(box, monkeypatch):
    from praisonaiagents.permissions import manager as module

    monkeypatch.setenv("PRAISONAI_SHELL_ENV_ALLOWLIST", "FOLDER,INNER,UNRELATED")
    monkeypatch.setenv("FOLDER", box.outside)
    monkeypatch.setenv("INNER", box.outside)
    monkeypatch.setenv("UNRELATED", "value-of-unrelated")
    seen = []
    real = module._first_texts
    monkeypatch.setattr(module, "_first_texts", lambda *args: seen.append(args) or real(*args))
    pm = box.manager(("bash:cat $FOLDER/*", DENY))
    command = f"bash:cat {box.outside}/x"
    assert pm.check(command).action == DENY
    assert "FOLDER" in str(seen) and "value-of-unrelated" not in str(seen)
    monkeypatch.setenv("FOLDER", "$INNER")  # a value that names another variable
    assert pm.check(command).action == DENY


@pytest.mark.skipif(os.name == "nt", reason="reads the POSIX user database")
def test_a_rule_for_a_user_added_later(box, monkeypatch):
    users = {}
    monkeypatch.setattr("pwd.getpwnam", users.__getitem__)
    pm = box.manager(("bash:cat ~late/*", DENY))
    command = f"bash:cat {box.outside}/x"
    assert pm.check(command).action != DENY
    users["late"] = types.SimpleNamespace(pw_dir=box.outside)
    assert pm.check(command).action == DENY


def test_a_derived_refusal_covers_the_bare_command_in_any_spelling(box):
    pm = box.manager()
    pm._approvals.append(PersistentApproval(
        pattern="bash:~/tool run *", approved=False, scope="session", derived=True,
    ))
    assert pm.check("bash:$HOME/tool run").action == DENY
    assert pm.check("bash:$HOME/tool walk").action != DENY
