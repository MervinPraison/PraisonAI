"""Config and flag permission rules apply to every agent a CLI command builds."""

import sys

import pytest
from praisonaiagents.permissions.manager import get_user_permissions, set_user_permissions

from praisonai_code.cli.features._approval_bridge import apply_user_permissions, resolve_run_approval


@pytest.fixture(autouse=True)
def _dirs(isolated_config_env, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR",  # set at import
                        str(tmp_path / "home" / ".praisonai" / "permissions"))
    (tmp_path / "home" / ".praisonai").mkdir(parents=True)
    (tmp_path / "work" / ".praisonai").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "work")
    previous = set_user_permissions(None)
    yield
    set_user_permissions(previous)


def _config(tmp_path, where, text):
    (tmp_path / where / ".praisonai" / "config.yaml").write_text("permissions:\n" + text)


def test_flags_are_layered_over_the_user_config(tmp_path):
    _config(tmp_path, "home", '  "read:*.txt": deny\n  "web:*": ask\n')
    apply_user_permissions({"web:*": "allow"})
    assert get_user_permissions() == {"read:*.txt": "deny", "web:*": "allow"}


def test_project_config_may_restrict_but_not_allow(tmp_path):
    _config(tmp_path, "work", '  "read:*.txt": deny\n  "bash:*": allow\n')
    apply_user_permissions()
    assert get_user_permissions() == {"read:*.txt": "deny"}


@pytest.mark.parametrize("user", [
    '  "bash:rm *": deny\n  "*": ask\n',
    '  default: ask\n  rules:\n    - {pattern: "bash:rm *", action: deny}\n',
])
@pytest.mark.parametrize("project, added", [
    ("permissions:\n", {}),
    ("permissions: []\n", {}),
    ('permissions: {"bash:rm *": null, "*": null}\n', {}),
    ('permissions: {"bash:rm *": ask, "read:*": ask}\n', {"read:*": "ask"}),
    ('permissions:\n  rules: [{pattern: "bash:rm *", action: ask}]\n', {}),
])
def test_project_config_keeps_the_users_restrictions(tmp_path, user, project, added):
    _config(tmp_path, "home", user)
    (tmp_path / "work" / ".praisonai" / "config.yaml").write_text(project)
    apply_user_permissions()
    assert get_user_permissions() == {"bash:rm *": "deny", "*": "ask", **added}


def test_rules_last_for_one_command(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app

    _config(tmp_path, "home", '  "read:*.txt": deny\n')
    seen = []
    monkeypatch.setattr("praisonai_code.cli.commands.permissions.get_project_permissions_dir",
                        lambda: seen.append(get_user_permissions()) or 1 / 0)
    CliRunner().invoke(app, ["permissions", "list"])
    assert seen == [{"read:*.txt": "deny"}] and get_user_permissions() == {}

    CliRunner().invoke(app, ["run", "--deny", "read:*.md", "--approval", "unknown", "go"])
    assert get_user_permissions() == {}


@pytest.fixture
def loads(monkeypatch):
    """Record each time the config (maybe remote) is resolved."""
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    calls, resolve = [], ConfigResolver.resolve
    monkeypatch.setattr(ConfigResolver, "resolve", lambda self, *a, **k: calls.append(self) or resolve(self, *a, **k))
    return calls


@pytest.mark.parametrize("argv", [
    ["version"], ["agents", "--help"], ["agents", "list"], ["chat", "--help"], ["run", "--help"], ["session", "list"],
], ids=" ".join)
def test_a_command_without_an_agent_does_not_load_the_config(loads, caplog, tmp_path, monkeypatch, argv):
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app, register_commands

    register_commands()
    (tmp_path / "home/.praisonai/config.yaml").write_text("- a\n")
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # else the legacy parser ignores argv
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert not loads and "No permission rules" not in caplog.text


def test_rules_are_loaded_once_from_the_folder_the_command_started_in(loads, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _config(tmp_path, "work", '  "read:*.txt": deny\n')
    apply_user_permissions({"web:*": "ask"})
    assert not loads
    monkeypatch.chdir(tmp_path)  # as ``run --worktree`` does
    with ThreadPoolExecutor(4) as pool:
        seen = list(pool.map(lambda _: get_user_permissions(), range(8)))
    assert seen == [{"read:*.txt": "deny", "web:*": "ask"}] * 8 and len(loads) == 1


def test_the_rules_of_a_command_are_kept_until_it_ends():
    import click

    with click.Context(click.Command("run")) as ctx:
        apply_user_permissions({"web:*": "ask"}, ctx)
        apply_user_permissions()  # the legacy entry point, inside the command
        assert get_user_permissions() == {"web:*": "ask"}
    apply_user_permissions()
    assert get_user_permissions() == {}


def test_run_loads_the_rules_once_with_its_flags(monkeypatch):
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app

    calls = []
    monkeypatch.setattr("praisonai_code.cli.features._approval_bridge.apply_user_permissions",
                        lambda rules, ctx: calls.append(rules) or 1 / 0)
    CliRunner().invoke(app, ["run", "--deny", "read:*.txt", "go"])
    assert calls == [{"read:*.txt": "deny"}]


def test_run_approval_uses_a_console_backend_for_rules_alone(monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    assert resolve_run_approval(None) is None
    config = resolve_run_approval(None, permissions_config={"read:*.txt": "deny"})
    assert config.permissions == {"read:*.txt": "deny"}
    assert config.backend.non_interactive is True
    auto = resolve_run_approval("auto", permissions_config={"read:*.txt": "deny"})
    assert type(auto.backend).__name__ == "AutoApproveBackend" and auto.permissions


@pytest.mark.parametrize("config, flags, target, action", [
    ('  "bash:*": allow\n', {"bash:rm *": "deny"}, "bash:rm x", "deny"),
    ('  "bash:*": ask\n', {"bash:rm *": "deny"}, "bash:rm x", "deny"),
    ('  "bash:*": allow\n', {"bash:rm *": "ask"}, "bash:rm x", "ask"),
    ('  "bash:rm *": allow\n', {"bash:*-f*": "deny"}, "bash:rm -f x", "deny"),
    ("", {"bash:*": {"action": "allow"}, "bash:rm *": "deny"}, "bash:rm x", "deny"),
    ("", {"read:*": "allow", "*": "ask"}, "read:x", "allow"),
    ("", {"web:*": "allow", "bash:git *": "allow", "bash:*": "deny", "*": "allow"}, "bash:git x", "allow"),
    ("", {"web:*": "allow", "bash:git *": "allow", "bash:*": "deny", "*": "allow"}, "bash:ls", "deny"),
])
def test_a_deny_or_ask_holds_next_to_a_broader_rule(tmp_path, config, flags, target, action):
    from praisonaiagents.permissions import PermissionManager

    if config:
        _config(tmp_path, "home", config)
    apply_user_permissions(flags)
    assert PermissionManager(storage_dir=str(tmp_path / "store")).check(target).action.value == action


def test_run_approval_without_a_stdin(monkeypatch):
    monkeypatch.setattr("sys.stdin", None)
    assert resolve_run_approval(None, permissions_config={"x": "ask"}).backend.non_interactive is True


def test_core_without_process_rules_keeps_working(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "praisonaiagents.permissions.user_rules", None)
    apply_user_permissions()
    assert not caplog.records
    apply_user_permissions({"read:*.txt": "deny"})
    assert "Upgrade praisonaiagents" in caplog.text


@pytest.mark.parametrize("text", ["agent:\n", "output: json\n", "- a\n"])
def test_a_malformed_config_is_reported_and_flags_still_apply(tmp_path, caplog, text):
    (tmp_path / "home/.praisonai/config.yaml").write_text(text)
    apply_user_permissions({"read:*.txt": "deny"})
    assert get_user_permissions() == {"read:*.txt": "deny"}
    assert "could not be loaded" in caplog.text


def test_config_warnings_are_left_to_commands_that_use_the_config(tmp_path, recwarn):
    (tmp_path / "home/.praisonai/config.yaml").write_text("unknown_key: 1\n")
    apply_user_permissions()
    assert not recwarn.list


def test_managed_config_is_fetched_once_per_process(monkeypatch):
    from praisonai_code.cli.configuration import resolver

    fetched = []
    monkeypatch.setattr(resolver, "_managed_fetches", {})
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_URL", "https://config.example/m.yaml")
    monkeypatch.setattr(resolver.ConfigResolver, "_fetch_managed_url",
                        lambda self, url, timeout: fetched.append(url) or {"permissions": {"bash:x": "deny"}})
    for _ in range(2):
        apply_user_permissions()
        assert get_user_permissions() == {"bash:x": "deny"}
        assert resolver.ConfigResolver().resolve().permissions == {"bash:x": "deny"}
    assert len(fetched) == 1
    resolver.ConfigResolver().resolve(force_refresh=True)
    assert len(fetched) == 2


def test_a_refused_managed_url_is_still_reported_to_the_command(monkeypatch):
    from praisonai_code.cli.configuration import resolver

    monkeypatch.setattr(resolver, "_managed_fetches", {})
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_URL", "file:///m.yaml")
    apply_user_permissions()
    with pytest.warns(UserWarning, match="unsafe managed config URL"):
        resolver.ConfigResolver().resolve()


@pytest.fixture
def ask_on_pipe(monkeypatch):
    """Ask one or more times with stdin on a pipe that stays open; returns the decisions."""
    import asyncio
    import os

    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
    from praisonaiagents.approval import ApprovalRequest

    read_fd, write_fd = os.pipe()

    def _ask(typed="", times=1):
        os.write(write_fd, typed.encode())
        backend = InteractiveCLIApprovalBackend()
        backend.ready_answers_only = True
        request = ApprovalRequest(tool_name="lookup", arguments={}, risk_level="low")
        return [asyncio.run(asyncio.wait_for(backend.request_approval(request), 10)) for _ in range(times)]

    _ask.send = lambda data: os.write(write_fd, data)
    with os.fdopen(read_fd) as stdin:
        monkeypatch.setattr("sys.stdin", stdin)
        yield _ask
        os.close(write_fd)


_pollable_pipe = pytest.mark.skipif(sys.platform == "win32", reason="a pipe cannot be polled on Windows")


@pytest.mark.parametrize("typed, approved", [
    ("a\n", True), *(pytest.param(typed, False, marks=_pollable_pipe) for typed in ("", "x\n", "d\n")),
])
def test_prompt_of_a_rule_takes_a_piped_answer_without_waiting(ask_on_pipe, typed, approved):
    assert ask_on_pipe(typed)[0].approved is approved


@_pollable_pipe
def test_prompt_of_a_rule_is_shown_before_it_waits(ask_on_pipe, monkeypatch):
    import io

    class _Caller(io.StringIO):
        """Answers once, when flushed output shows the question."""
        answered = False

        def flush(self):
            if not self.answered and "Your choice" in self.getvalue():
                self.answered = True
                ask_on_pipe.send(b"a\n")

    monkeypatch.setattr("sys.stdout", _Caller())
    assert ask_on_pipe()[0].approved is True


@pytest.mark.parametrize("typed, expected", [
    ("a\na\n", [(True, None), (True, None)]),
    ("d\nread it instead\na\n", [(False, "read it instead"), (True, None)]),
])
def test_prompts_of_a_rule_use_answers_sent_together(ask_on_pipe, typed, expected):
    assert [(d.approved, d.feedback) for d in ask_on_pipe(typed, times=2)] == expected


@pytest.mark.parametrize("typed, approved", [("", False), ("n", False), ("N", False), ("o", True), ("a", True)])
def test_console_prompt_takes_the_answers_of_the_default_prompt(monkeypatch, typed, approved):
    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
    from praisonaiagents.approval import ApprovalRequest

    answers = iter([typed, "A" if not approved else "d", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    request = ApprovalRequest(tool_name="lookup", arguments={}, risk_level="low")
    assert InteractiveCLIApprovalBackend()._prompt_user(request) == (approved, False, "command", None)


@pytest.mark.parametrize("backend_name", ["console", "default"])
def test_a_prompt_is_shown_while_stdout_is_captured(monkeypatch, backend_name):
    import asyncio
    import io
    import sys

    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
    from praisonaiagents.approval import ApprovalRequest

    class _Terminal(io.StringIO):
        def isatty(self):
            return True

    terminal, captured = _Terminal(), io.StringIO()
    monkeypatch.setattr("sys.stdin", _Terminal("n\n"))
    monkeypatch.setattr("sys.__stdout__", terminal)
    monkeypatch.setattr("sys.stdout", captured)
    backend = InteractiveCLIApprovalBackend()
    backend.default_prompt = backend_name == "default"
    request = ApprovalRequest(tool_name="lookup", arguments={}, risk_level="low")
    decision = asyncio.run(backend.request_approval(request))
    assert decision.approved is False and sys.stdout is captured
    assert "lookup" in terminal.getvalue() and captured.getvalue() == ""


@pytest.mark.parametrize("approval, terminal, implied", [(None, False, True), (None, True, False), ("console", False, False)])
def test_a_console_that_only_rules_imply_is_marked(approval, terminal, implied, monkeypatch):
    from praisonai_code.cli.features._approval_bridge import resolve_run_approval

    monkeypatch.setattr("sys.stdin", type("In", (), {"isatty": lambda self: terminal})())
    config = resolve_run_approval(approval, permissions_config={"read:*": "allow"})
    assert getattr(config.backend, "implied_by_rules", False) is implied


def test_a_refusal_without_a_terminal_names_the_reason():
    import asyncio

    from praisonaiagents.approval.protocols import ApprovalRequest
    from praisonai_code.cli.features._approval_bridge import resolve_run_approval

    backend = resolve_run_approval(None, permissions_config={"*": "ask"}).backend
    backend.non_interactive = True
    decision = asyncio.run(backend.request_approval(ApprovalRequest("lookup", {"q": "x"}, "low")))
    assert not decision.approved and "No terminal" in decision.reason


@pytest.mark.parametrize("rules,command,approved", [
    ({"bash:echo *": "allow", "*": "deny"}, "echo hi", True),
    ({"execute_command": "allow"}, "echo hi", True),
    ({"tool:execute_command": "allow"}, "echo hi", True),
    ({"bash:rm *": "ask", "execute_command": "allow"}, "rm x", False),
    ({"bash:rm *": "deny", "*": "allow"}, "echo hi && rm x", False),
    ({"read:*": "allow"}, "echo hi", False),
])
def test_command_line_backend_reads_every_way_to_name_a_call(tmp_path, monkeypatch, rules, command, approved):
    import asyncio

    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend
    from praisonaiagents.approval import ApprovalRequest

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    backend = InteractiveCLIApprovalBackend(
        project_dir=str(tmp_path), non_interactive=True, permissions_config=rules)
    request = ApprovalRequest(tool_name="execute_command", arguments={"command": command}, risk_level="critical")
    assert asyncio.run(backend.request_approval(request)).approved is approved
