"""Unit tests for POSIX shell and wrapper command unwrapping in PermissionManager."""

import os
import tempfile

import pytest

from praisonaiagents.permissions import (
    PermissionAction,
    PermissionManager,
    PermissionRule,
)
from praisonaiagents.permissions.command_parser import parse_command, variable_settings


@pytest.fixture
def workspace():
    with tempfile.TemporaryDirectory() as root:
        real_root = os.path.realpath(root)
        os.makedirs(os.path.join(real_root, "sub"), exist_ok=True)
        yield real_root


@pytest.fixture
def manager(workspace):
    with tempfile.TemporaryDirectory() as tmp:
        mgr = PermissionManager(storage_dir=tmp, workspace_root=workspace)
        mgr.add_rule(
            PermissionRule(pattern="bash:*", action=PermissionAction.ALLOW, priority=1)
        )
        mgr.add_rule(
            PermissionRule(pattern="write:*", action=PermissionAction.ALLOW, priority=1)
        )
        mgr.add_rule(
            PermissionRule(pattern="bash:rm *", action=PermissionAction.DENY, priority=100)
        )
        yield mgr


SHELL_CLUSTERED_AND_POST_OPTION_CASES = [
    'bash -lc "rm -rf /etc/target"',
    'sh -ec "rm -rf /etc/target"',
    'zsh -xc "rm -rf /etc/target"',
    'bash -euxc "rm -rf /etc/target"',
    'bash -cl "rm -rf /etc/target"',
    'bash -c -l "rm -rf /etc/target"',
    'bash -c -- "rm -rf /etc/target"',
    'bash -c -o pipefail "rm -rf /etc/target"',
    'bash -c +o errexit "rm -rf /etc/target"',
    'bash -c -O extglob "rm -rf /etc/target"',
    'bash -co pipefail "rm -rf /etc/target"',
]

ENV_WRAPPER_CASES = [
    'env -S "rm -rf /etc/target"',
    'env --split-string="rm -rf /etc/target"',
    'env --split-string "rm -rf /etc/target"',
    'env -S "rm -rf" /etc/target',
    'env -i -S "rm -rf /etc/target"',
    'env -iS "rm -rf /etc/target"',
    'env -S "FOO=bar rm -rf /etc/target"',
    'env -S "-i FOO=bar rm -rf /etc/target"',
    'env -i FOO=bar rm -rf /etc/target',
    'env -u HOME FOO=bar BAR=baz rm -rf /etc/target',
    'env -- FOO=bar rm -rf /etc/target',
    'env -S "bash -lc \'rm -rf /etc/target\'"',
]

TIMEOUT_AND_STDBUF_CASES = [
    "timeout -s KILL 5 rm -rf /etc/target",
    "timeout --signal KILL 5 rm -rf /etc/target",
    "timeout --signal=KILL 5s rm -rf /etc/target",
    "timeout -k 2s 5 rm -rf /etc/target",
    "timeout --kill-after 2s --signal TERM 5 rm -rf /etc/target",
    "timeout -vs KILL 5 rm -rf /etc/target",
    "stdbuf -o L rm -rf /etc/target",
    "stdbuf -i 0 -o L -e 0 rm -rf /etc/target",
    "stdbuf --output L rm -rf /etc/target",
    "stdbuf --input 0 --output L --error 0 rm -rf /etc/target",
    "stdbuf --output=L rm -rf /etc/target",
]


class TestShellWrapperUnwrapping:
    @pytest.mark.parametrize(
        "cmd",
        SHELL_CLUSTERED_AND_POST_OPTION_CASES
        + ENV_WRAPPER_CASES
        + TIMEOUT_AND_STDBUF_CASES,
    )
    def test_parse_command_extracts_inner_executable_and_path(self, cmd):
        ops = parse_command(cmd)
        rm_ops = [op for op in ops if op.executable == "rm"]
        assert rm_ops, f"Expected rm op from {cmd!r}, got {ops!r}"
        assert "/etc/target" in rm_ops[0].path_args

    @pytest.mark.parametrize(
        "cmd",
        SHELL_CLUSTERED_AND_POST_OPTION_CASES
        + ENV_WRAPPER_CASES
        + TIMEOUT_AND_STDBUF_CASES,
    )
    def test_deny_rule_matches_wrapped_rm(self, manager, cmd):
        result = manager.check(f"bash:{cmd}")
        assert result.is_denied, f"Expected DENY for {cmd!r}, got {result!r}"

    @pytest.mark.parametrize(
        "cmd",
        [
            'bash -lc "cat /etc/hosts"',
            'sh -ec "cat /etc/hosts"',
            'zsh -xc "cat /etc/hosts"',
            'bash -c -l "cat /etc/hosts"',
            'bash -c -- "cat /etc/hosts"',
            'bash -c -o pipefail "cat /etc/hosts"',
            'env -S "cat /etc/hosts"',
            'env --split-string="cat /etc/hosts"',
            'env -i FOO=bar cat /etc/hosts',
            "timeout -s KILL 5 cat /etc/hosts",
            "timeout --kill-after 2s 5 cat /etc/hosts",
            "stdbuf -o L cat /etc/hosts",
            "stdbuf --output L cat /etc/hosts",
        ],
    )
    def test_workspace_boundary_and_external_dir_gate_apply(self, manager, cmd):
        # Default external_dir policy asks for approval on out-of-workspace paths.
        result = manager.check(f"bash:{cmd}")
        assert result.needs_approval, f"Expected ASK for {cmd!r}, got {result!r}"

        # Explicit external_dir DENY blocks the wrapped command too.
        manager.add_rule(
            PermissionRule(
                pattern="external_dir:*",
                action=PermissionAction.DENY,
                priority=100,
            )
        )
        denied = manager.check(f"bash:{cmd}")
        assert denied.is_denied, f"Expected external_dir DENY for {cmd!r}, got {denied!r}"

    def test_in_workspace_wrapped_read_still_allowed(self, manager, workspace):
        target = os.path.join(workspace, "sub", "note.txt")
        for cmd in (
            f'bash -lc "cat {target}"',
            f'bash -c -- "cat {target}"',
            f"timeout -s TERM 5 cat {target}",
            f"stdbuf -o L cat {target}",
        ):
            result = manager.check(f"bash:{cmd}")
            assert result.is_allowed, f"Expected ALLOW for {cmd!r}, got {result!r}"

    def test_shell_non_command_option_and_script_file_not_misread(self):
        # ``-onoclobber`` carries ``c`` inside the option value for ``-o``.
        ops = parse_command("bash -onoclobber script.sh")
        assert ops[0].executable == "bash"
        # ``--`` terminates shell options before ``-c``.
        ops2 = parse_command("bash -- -c script.sh")
        assert ops2[0].executable == "bash"
        # ``-c`` after a script filename is an argument to the script.
        ops3 = parse_command("bash script.sh -c arg")
        assert ops3[0].executable == "bash"

    def test_variable_settings_sees_clustered_and_post_option_shells_and_env_split(self):
        assert variable_settings("bash -lc 'A=1 git status'") == ["A=1 git status"]
        assert variable_settings("bash -c -l 'A=1 git status'") == ["A=1 git status"]
        assert variable_settings("bash -c -- 'A=1 git status'") == ["A=1 git status"]
        assert variable_settings("env -S 'git status -s'") == ["env -S 'git status -s'"]
        assert variable_settings("env git status") == []
