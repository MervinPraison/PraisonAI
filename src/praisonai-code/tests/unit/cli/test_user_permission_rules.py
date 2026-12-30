"""Config and flag permission rules apply to every agent a CLI command builds."""

import sys
import threading
import time

import pytest
from praisonaiagents.permissions.manager import get_user_permissions, set_user_permissions

from praisonai_code.cli.features._approval_bridge import (
    apply_user_permissions, resolve_run_approval, user_permissions_for_call,
)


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
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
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
    ('permissions: {"bash:rm *": ask, "read:*": ask}\n', {"read:*": "ask"}),
    ('permissions:\n  rules: [{pattern: "bash:rm *", action: ask}]\n', {}),
])
def test_project_config_keeps_the_users_restrictions(tmp_path, user, project, added):
    _config(tmp_path, "home", user)
    (tmp_path / "work" / ".praisonai" / "config.yaml").write_text(project)
    apply_user_permissions()
    assert get_user_permissions() == {"bash:rm *": "deny", "*": "ask", **added}


@pytest.mark.parametrize("user", ['  "*": deny\n', "  default: deny\n"])
@pytest.mark.parametrize("project", [
    'permissions:\n  rules: [{pattern: "read:*", action: ask}]\n', 'permissions: {"read:*": ask}\n'])
def test_the_users_rules_come_before_those_of_a_project(tmp_path, user, project):
    """The order decides which rule a catch-all gives way to."""
    _config(tmp_path, "home", user)
    (tmp_path / "work" / ".praisonai" / "config.yaml").write_text(project)
    apply_user_permissions()
    assert list(get_user_permissions().items()) == [("*", "deny"), ("read:*", "ask")]


@pytest.mark.parametrize("enforce", [True, False])
def test_flags_do_not_replace_the_rules_of_a_managed_policy(tmp_path, monkeypatch, enforce):
    from praisonai_code.cli.commands.run import _apply_config_defaults

    (tmp_path / "managed").mkdir()
    (tmp_path / "managed" / "config.yaml").write_text(
        f'enforce: {str(enforce).lower()}\n'
        'permissions:\n  default: deny\n  rules: [{pattern: "read:*", action: allow}, {pattern: "bash:*", action: deny}]\n')
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    flags = {"bash:*": "allow", "*": "allow", "write:*": "deny"}
    expected = {"read:*": "allow", "bash:*": "deny", "*": "deny", "write:*": "deny"} if enforce \
        else {"read:*": "allow", **flags}
    apply_user_permissions(flags)
    assert get_user_permissions() == expected
    assert _apply_config_defaults(None, None, flags)[2] == expected


@pytest.mark.parametrize("text", [
    '  "bash:rm *": DENY\n  "read:*": Allow\n  default: " Ask "\n',
    '  default: ASK\n  rules:\n    - {pattern: "bash:rm *", action: Deny}\n    - {pattern: "read:*", action: ALLOW}\n',
])
def test_the_case_of_an_action_in_the_config_does_not_matter(tmp_path, text):
    _config(tmp_path, "home", text)
    _config(tmp_path, "work", '  "bash:*": ALLOW\n  "bash:rm *": ASK\n')  # still may not allow or weaken
    apply_user_permissions()
    assert get_user_permissions() == {"bash:rm *": "deny", "read:*": "allow", "*": "ask"}


@pytest.mark.parametrize("where", ["home", "work"])
@pytest.mark.parametrize("rule", ['"bash:rm *": denied', '"bash:rm *":', 'rules: [{pattern: "bash:rm *", action: denied}]',
                                  'deny: {"bash:rm *": 1}', '404: deny'])
def test_a_config_rule_that_cannot_be_read_stops_the_run_and_is_named(tmp_path, where, rule):
    _config(tmp_path, "home", '  "read:*": allow\n')
    _config(tmp_path, where, f'  "read:*": allow\n  {rule}\n')
    apply_user_permissions()
    with pytest.raises(ValueError) as error:
        get_user_permissions()
    assert f"{tmp_path / where / '.praisonai/config.yaml'}, line 3: " in str(error.value) or "deny:" in rule
    assert str(tmp_path / where) in str(error.value)


@pytest.mark.parametrize("text, expected", [
    ('  "bash:rm *": {action: Deny, description: no}\n', {"bash:rm *": "deny"}),
    ('  deny: ["bash:rm *"]\n  allow: "bash:*"\n', {"bash:rm *": "deny", "bash:*": "allow"}),
    ('  permissions: {"bash:rm *": deny}\n', {"bash:rm *": "deny"}),
])
def test_the_config_takes_the_other_forms_too(tmp_path, text, expected):
    _config(tmp_path, "home", text)
    apply_user_permissions()
    assert list(get_user_permissions().items()) == list(expected.items())


@pytest.mark.parametrize("name, text, problem", [
    ("rules.yaml", '"read:*": allow\n"bash:*": denny\n', "rules.yaml, line 2: The permission rule for 'bash:*'"),
    ("rules.json", '{"read:*": "allow",\n"bash:*": "denny"}', "rules.json, line 2: The permission rule for 'bash:*'"),
    ("rules.yaml", '"bash:*": [\n', "rules.yaml cannot be read"),
    ("rules.json", "{", "rules.json cannot be read"),
    ("rules.yaml", None, "rules.yaml cannot be read"),
    ("rules.yaml", "agents: {a: {role: r}}\npermissions: {'bash:*': deny}\n", "The permission rule for 'agents'"),
])
def test_a_permissions_file_that_cannot_be_read_stops_the_run(tmp_path, name, text, problem):
    import typer

    from praisonai_code.cli.commands.run import _parse_permissions

    if text is not None:
        (tmp_path / name).write_text(text)
    with pytest.raises(typer.BadParameter) as error:
        _parse_permissions(["read:*"], None, str(tmp_path / name), None)
    assert problem in str(error.value)


@pytest.mark.parametrize("text", [
    '"bash:rm *": deny\n"bash:*": allow\n', 'permissions: {"bash:rm *": deny, "bash:*": allow}\n',
    'allow: ["bash:*"]\ndeny: ["bash:rm *"]\n',
])
def test_each_form_of_a_permissions_file_applies(tmp_path, text):
    from praisonai_code.cli.commands.run import _parse_permissions

    (tmp_path / "rules.yaml").write_text(text)
    rules = _parse_permissions(None, None, str(tmp_path / "rules.yaml"), None)
    assert list(rules.items()) == [("bash:rm *", "deny"), ("bash:*", "allow")]


def test_the_permission_default_flag_takes_any_case_and_no_other_word():
    import typer

    from praisonai_code.cli.commands.run import _parse_permissions

    assert _parse_permissions(None, None, None, "DENY") == {"*": "deny"}
    with pytest.raises(typer.BadParameter, match="allow, deny or ask"):
        _parse_permissions(None, None, None, "denied")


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


@pytest.mark.parametrize("text", ["agent: x\n", "output: json\n", "- a\n"])
def test_a_malformed_config_is_reported_and_flags_still_apply(tmp_path, caplog, text):
    (tmp_path / "home/.praisonai/config.yaml").write_text(text)
    apply_user_permissions({"read:*.txt": "deny"})
    assert get_user_permissions() == {"read:*.txt": "deny"}
    assert "could not be loaded" in caplog.text


@pytest.mark.parametrize("source", ["home", "work", "PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT"])
@pytest.mark.parametrize("section", ["agent", "permissions"])
def test_a_config_with_a_syntax_error_is_named(tmp_path, monkeypatch, caplog, source, section):
    text = section + ":\n  read:*.txt: deny\n key: [\n"
    if source == "PRAISONAI_CONFIG_CONTENT":
        name = source
        monkeypatch.setenv(source, text)
    else:
        path = tmp_path / source / ".praisonai/config.yaml"
        if source == "PRAISONAI_CONFIG":
            path = tmp_path / "other.yaml"
            monkeypatch.setenv(source, str(path))
        path.write_text(text)
        name = str(path)
    apply_user_permissions({"write:*": "deny"})
    if section == "permissions":  # it has rules, so nothing runs without them
        for _ in range(2):
            with pytest.raises(ValueError, match="The permission rules in .* cannot be read: line [23]") as error:
                get_user_permissions()
            assert name in str(error.value) and "*.txt" not in str(error.value)
        return
    assert get_user_permissions() == {"write:*": "deny"}
    assert [r.getMessage().split(":", 1)[0] for r in caplog.records if name in r.getMessage()] == [
        f"No permission rules read from {name}, which could not be loaded"]
    assert "line 2" in caplog.text or "line 3" in caplog.text
    assert "*.txt" not in caplog.text


@pytest.mark.parametrize("name, text", [
    ("other.toml", b'broken = @\n[permissions]\n"bash:*" = "deny"\n'),
    ("other.toml", b'broken = @\npermissions = {"bash:*" = "deny"}\n'),
    ("other.yaml", 'permissions: {"bash:*": deny}\nkey: [\n'.encode("utf-16")),
    ("folder.yaml", None),
])
def test_a_config_that_may_hold_rules_stops_the_run_in_each_format(tmp_path, monkeypatch, name, text):
    path = tmp_path / name
    path.mkdir() if text is None else path.write_bytes(text)
    monkeypatch.setenv("PRAISONAI_CONFIG", str(path))
    apply_user_permissions()
    with pytest.raises(ValueError, match="The permission rules in .* cannot be read"):
        get_user_permissions()


def test_a_file_named_like_the_variable_does_not_stand_for_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", 'permissions: {"bash:*": deny}\nkey: [\n')
    (tmp_path / "work/PRAISONAI_CONFIG_CONTENT").write_text("no config")
    apply_user_permissions()
    with pytest.raises(ValueError, match="cannot be read"):
        get_user_permissions()


@pytest.mark.parametrize("argv", [["acp"], ["serve", "acp"], ["serve", "acp", "--deny", "read:*"]])
def test_an_ide_server_does_not_start_with_rules_that_cannot_be_read(tmp_path, argv):
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app, register_commands

    register_commands()
    _config(tmp_path, "home", '  "bash:*": denny\n')
    result = CliRunner().invoke(app, argv)
    assert result.exit_code == 2 and "denny" in result.output


def test_a_permissions_file_that_refers_to_itself_is_refused(tmp_path):
    import typer

    from praisonai_code.cli.commands.run import _parse_permissions

    (tmp_path / "rules.yaml").write_text("&loop [*loop]\n")
    with pytest.raises(typer.BadParameter, match="must map patterns"):
        _parse_permissions(None, None, str(tmp_path / "rules.yaml"), None)


def test_a_flag_comes_before_the_default_of_the_file(tmp_path):
    from praisonai_code.cli.commands.run import _parse_permissions

    (tmp_path / "rules.yaml").write_text("default: deny\n")
    assert list(_parse_permissions(["web:read *"], None, str(tmp_path / "rules.yaml"), None)) == ["web:read *", "*"]


@pytest.mark.parametrize("home, project", [
    ("", "agent: x\npermissions: {'bash:*': deny}\n"),
    ("  'read:*': allow\n", "agent: x\npermissions: {'bash:*': deny}\n"),
])
def test_a_config_that_is_refused_does_not_take_its_rules_along(tmp_path, home, project):
    _config(tmp_path, "home", home)
    path = tmp_path / "work/.praisonai/config.yaml"
    path.write_text(project)
    apply_user_permissions()
    with pytest.raises(ValueError, match="The permission rules in .* cannot be read") as error:
        get_user_permissions()
    assert str(path) in str(error.value)

@pytest.mark.parametrize("command", ["run", "batch", "judge"])
def test_the_help_of_tracker_says_what_an_ask_rule_does(command):
    from typer.testing import CliRunner

    from praisonai_code.cli.commands.tracker import app

    help_text = " ".join(CliRunner().invoke(app, [command, "--help"]).output.replace("\u2502", " ").split())
    assert "approved without a question, also those that an" in help_text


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


def _in_thread(target, *args):
    thread = threading.Thread(target=target, args=args, daemon=True)
    thread.start()
    return thread


@pytest.mark.parametrize("first_to_end", ["older", "newer"])
def test_overlapping_run_commands_each_remove_their_own_rules(tmp_path, monkeypatch, first_to_end):
    import typer

    from praisonai_code.cli.app import app, register_commands

    register_commands()
    command = typer.main.get_command(app)
    _config(tmp_path, "home", '  "read:*.txt": deny\n')
    started, end = ({name: threading.Event() for name in ("older", "newer")} for _ in range(2))

    def run_prompt(prompt, *args, **kwargs):
        started[prompt].set()
        assert end[prompt].wait(20)

    monkeypatch.setattr("praisonai_code.cli.commands.run._run_prompt", run_prompt)
    set_user_permissions({"host:*": "ask"})
    threads = {}
    for name in ("older", "newer"):
        threads[name] = _in_thread(
            lambda name=name: command.main(["run", "--deny", f"{name}:*", name], standalone_mode=False))
        assert started[name].wait(20)
    assert get_user_permissions() == {"read:*.txt": "deny", "newer:*": "deny"}

    last_to_end = {"older": "newer", "newer": "older"}[first_to_end]
    end[first_to_end].set()
    threads[first_to_end].join(20)
    assert get_user_permissions() == {"read:*.txt": "deny", f"{last_to_end}:*": "deny"}
    end[last_to_end].set()
    threads[last_to_end].join(20)
    assert get_user_permissions() == {"host:*": "ask"}


def test_a_legacy_call_keeps_its_rules_when_the_command_beside_it_ends(tmp_path, loads):
    import click

    _config(tmp_path, "home", '  "read:*.txt": deny\n')
    rules = {"read:*.txt": "deny", "web:*": "deny"}
    command = click.Context(click.Command("run"))
    apply_user_permissions({"web:*": "deny"}, command)
    with user_permissions_for_call():
        assert get_user_permissions() == rules
        command.close()
        assert get_user_permissions() == rules
    assert get_user_permissions() == {} and len(loads) == 1


def test_a_legacy_call_keeps_rules_set_inside_the_command():
    import click

    with click.Context(click.Command("run")) as ctx:
        apply_user_permissions(None, ctx)
        set_user_permissions({"web:*": "deny"})
        with user_permissions_for_call():
            assert get_user_permissions() == {"web:*": "deny"}
        assert get_user_permissions() == {"web:*": "deny"}
    assert get_user_permissions() == {}


def test_a_command_may_start_while_another_one_loads_a_managed_config(managed_url, monkeypatch):
    import click

    from praisonai_code.cli.configuration import resolver

    loading = threading.Event()

    def fetch(self, url, timeout):
        loading.set()
        time.sleep(0.2)  # the other command asks for the rules meanwhile
        return {"permissions": {"bash:x": "deny"}}

    monkeypatch.setattr(resolver.ConfigResolver, "_fetch_managed_url", fetch)
    first, second = (click.Context(click.Command("run")) for _ in range(2))
    apply_user_permissions(None, first)
    thread = _in_thread(get_user_permissions)
    assert loading.wait(20)
    other = _in_thread(apply_user_permissions, {"web:*": "ask"}, second)
    thread.join(20)
    other.join(20)
    assert not thread.is_alive() and not other.is_alive()
    assert get_user_permissions() == {"bash:x": "deny", "web:*": "ask"}
    first.close()
    second.close()
    assert get_user_permissions() == {}


@pytest.fixture
def managed_url(monkeypatch):
    from praisonai_code.cli.configuration import resolver

    monkeypatch.setattr(resolver, "_managed_fetches", {})
    monkeypatch.setattr(resolver, "_is_safe_managed_url", lambda url: True)
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_URL", "https://config.example/m.yaml")


@pytest.mark.parametrize("last_good", [None, {"permissions": {"bash:old": "deny"}}])
def test_a_failed_managed_fetch_is_repeated_by_the_next_command(managed_url, monkeypatch, last_good):
    import io
    import json

    import click

    from praisonai_code.cli.configuration.resolver import ConfigResolver

    requests, online = [], False

    def urlopen(url, timeout):
        requests.append(url)
        if not online:
            raise OSError("offline")
        return io.BytesIO(b'permissions: {"bash:x": deny}')

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    if last_good:
        copy = ConfigResolver()._managed_cache_path("https://config.example/m.yaml")
        copy.parent.mkdir(parents=True)
        copy.write_text(json.dumps(last_good))
    offline = last_good["permissions"] if last_good else {}
    with click.Context(click.Command("run")) as ctx:
        apply_user_permissions(None, ctx)
        assert get_user_permissions() == offline
        assert ConfigResolver().resolve().permissions == offline
        assert len(requests) == 1  # one wait for a server that does not answer
    online = True
    for _ in range(2):
        with click.Context(click.Command("run")) as ctx:
            apply_user_permissions(None, ctx)
            assert get_user_permissions() == {"bash:x": "deny"}
        assert ConfigResolver().resolve().permissions == {"bash:x": "deny"}
    assert len(requests) == 2


def test_a_failed_managed_fetch_is_repeated_without_a_command(managed_url, monkeypatch):
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    replies = iter([None, {"permissions": {"bash:x": "deny"}}])
    monkeypatch.setattr(ConfigResolver, "_fetch_managed_url", lambda self, url, timeout: next(replies))
    assert ConfigResolver().resolve().permissions == {}
    assert ConfigResolver().resolve().permissions == {"bash:x": "deny"}


@pytest.mark.parametrize("text, noted", [
    ("permissions: {'read:*': deny}\n", True),
    ("agents: {a: {role: r, permissions: {'read:*': deny}}}\n", True),
    ("agents: {a: {role: r}}\n", False),
    ("- a\n", False),
    ("a: [\n", False),
])
@pytest.mark.parametrize("older_core", [True, False])
def test_workflow_run_notes_file_permissions_an_older_core_ignores(monkeypatch, caplog, text, noted, older_core):
    from typer.testing import CliRunner

    from praisonai_code.cli.app import app, register_commands

    register_commands()
    with open("w.yaml", "w") as f:
        f.write(text)
    if older_core:
        monkeypatch.delattr("praisonaiagents.permissions.manager.attach_file_permissions")
    ran = []
    monkeypatch.setattr("praisonai_code._wrapper_bridge.run_wrapper_command", lambda argv, **k: ran.append(argv))
    result = CliRunner().invoke(app, ["workflow", "run", "w.yaml"])
    assert ran, result.output
    assert ("Upgrade praisonaiagents" in caplog.text) is (noted and older_core)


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


@pytest.mark.parametrize("typed, approved", [
    ("a\n", True), ("", False), ("a", False), ("x\n", False), ("d\n", False),
])
def test_prompt_of_a_rule_takes_a_piped_answer_without_waiting(ask_on_pipe, typed, approved):
    assert ask_on_pipe(typed)[0].approved is approved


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
    ({"execute_command": "allow"}, "echo hi && echo ho", True),
    ({"execute_command": "allow", "*": "deny"}, "echo hi && echo ho", True),
    ({"execute_command": "allow", "bash:rm *": "ask"}, "ls && rm x", False),
    ({"execute_command": "allow", "bash:rm *": "ask", "*": "ask"}, "ls && rm x", False),
    ({"execute_command": "allow", "bash:rm *": "ask", "*": "ask"}, "ls && pwd", True),
    ({"exec*": "allow", "bash:rm *": "ask"}, "ls && rm x", False),
    ({"exec*": "allow"}, "echo $HOME", True),
    ({"execute_command": "ask", "*": "allow"}, "ls && pwd", False),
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


def _backend(tmp_path, rules, **kwargs):
    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend

    return InteractiveCLIApprovalBackend(
        project_dir=str(tmp_path / "work"), non_interactive=True, permissions_config=rules, **kwargs)


def _decide(backend, tool, **arguments):
    import asyncio

    from praisonaiagents.approval import ApprovalRequest

    return asyncio.run(backend.request_approval(
        ApprovalRequest(tool_name=tool, arguments=arguments, risk_level="medium", agent_name="a")))


@pytest.mark.parametrize("to, expected", [("a", False), ("b", True)])
@pytest.mark.parametrize("default", ["ask", "deny"])
def test_a_rule_on_the_first_argument_is_seen_next_to_a_catch_all(tmp_path, monkeypatch, default, to, expected):
    from praisonai_code.cli.features._approval_bridge import resolve_run_approval
    from praisonaiagents import Agent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))

    def send(to: str) -> str:
        """Send."""
        return "RAN"

    agent = Agent(name="a", instructions="i", tools=[send], approval=resolve_run_approval(
        None, permissions_config={"send:a": "deny", "send": "allow", "*": default}))
    assert (agent.execute_tool("send", {"to": to}) == "RAN") is expected


@pytest.mark.parametrize("tool, arguments", [
    ("grep", {"pattern": "K", "path": ".env"}),
    ("code_read_file", {"path": ".env"}),
    ("read_multiple_files", {"paths": [".env"]}),
])
@pytest.mark.parametrize("form", ["{}", "tool:{}"])
def test_an_allowed_read_tool_does_not_answer_for_its_paths(tmp_path, tool, arguments, form):
    backend = _backend(tmp_path, {form.format(tool): "allow", "read:*.env": "ask"})
    assert _decide(backend, tool, **arguments).approved is False


@pytest.mark.parametrize("rules, arguments, approved", [
    ({"bash:*": "allow"}, {"command": "cat a.txt"}, True),
    ({"bash:*": "allow"}, {"command": "cat a.txt", "cwd": "sub"}, True),
    ({"bash:*": "allow"}, {"command": "cat ../a.txt", "cwd": "sub"}, True),
    ({"bash:*": "allow"}, {"command": "cat ../outside.txt"}, False),
    ({"bash:*": "allow"}, {"command": "touch ../new.txt"}, False),
    ({"bash:*": "allow"}, {"command": "ls", "cwd": ".."}, False),
    ({"bash:*": "allow"}, {"command": "cat outside.txt", "Cwd=": ".."}, False),
    ({"bash:*": "allow"}, {"command": "ls", "cwd": "no-such-folder"}, False),  # runs in the home folder
    ({"bash:*": "allow", "external_dir:*": "ask"}, {"command": "cat ../outside.txt"}, False),
    ({"bash:*": "allow", "external_dir:*": "allow"}, {"command": "cat outside.txt", "cwd": ".."}, True),
    ({"execute_command": "allow"}, {"command": "cat ../outside.txt"}, False),
    ({"execute_command": "allow", "*": "deny"}, {"command": "cat ../outside.txt"}, False),
    ({"execute_command": "allow", "bash:rm *": "ask"}, {"command=": "rm x"}, False),
    ({"bash:ls *": "allow"}, {"command": "ls -l", "env": {"PATH": "bin"}}, False),
    ({"bash:*": "allow"}, {"command": "ls", "env": {}}, True),
    ({"bash:*": "allow", "tool:execute_command:*": "allow"}, {"command": "ls", "env": {"A": "b"}}, True),
    ({"bash:ls *": "allow"}, {"command": "env A=b ls -l"}, False),
    ({"bash:ls *": "allow", "bash:env A=b ls *": "allow"}, {"command": "env A=b ls -l"}, True),
    ({"bash:*": "allow"}, {"command": "env A=b ls -l"}, True),
    ({"execute_command": "allow"}, {"command": "ls -l", "env": {"A": "b"}}, False),
    ({"exec*": "allow"}, {"command": "ls -l", "env": {"A": "b"}}, False),
    ({"exec*": "allow"}, {"command": "ls", "cwd": ".."}, False),
    ({"execute_command:ls *": "allow"}, {"command": "ls -l", "env": {"PATH": "bin"}}, False),
    ({"execute_command:ls *": "allow"}, {"command": "ls -l", "cwd": "sub"}, True),
    ({"execute_command:ls *": "allow"}, {"command": "ls -l", "cwd": ".."}, False),
    ({"execute_command:ls *": "allow", "external_dir:*": "allow"}, {"command": "ls -l", "cwd": ".."}, True),
    ({"execute_command:*": "allow"}, {"command": "cat ../outside.txt"}, False),
    ({"execute_command:*": "allow", "external_dir:*": "ask"}, {"command": "ls", "cwd": ".."}, False),
    ({"*": "allow"}, {"command": "cat ../outside.txt"}, True),
    ({"*": "allow"}, {"command": "ls", "cwd": "..", "env": {"A": "b"}}, True),
    ({"external_dir:*": "ask", "*": "allow"}, {"command": "cat ../outside.txt"}, False),
    ({"external_dir:*": "ask", "*": "allow"}, {"command": "ls", "cwd": ".."}, False),
])
def test_a_command_allowed_by_its_text_stays_inside_the_project(tmp_path, rules, arguments, approved):
    (tmp_path / "work" / "sub").mkdir()
    assert _decide(_backend(tmp_path, rules), "execute_command", **arguments).approved is approved


def test_a_saved_answer_still_covers_a_path_outside_the_project(tmp_path):
    from praisonaiagents.permissions import PermissionAction, PermissionRule

    backend = _backend(tmp_path, {"bash:*": "ask"})
    backend.permission_manager.add_rule(PermissionRule(
        pattern="execute_command:cat ../outside.txt", action=PermissionAction.ALLOW, priority=100))
    assert _decide(backend, "execute_command", command="cat ../outside.txt").approved is True


@pytest.mark.parametrize("tool", ["execute_command", "bash"])
@pytest.mark.parametrize("saved, covered, others", [
    ({}, [{}, {"cwd": "."}, {"timeout": 5}], [{"cwd": "sub"}, {"cwd": ".."}, {"env": {"PATH": "bin"}}]),
    ({"cwd": "sub"}, [{"cwd": "sub"}, {"cwd": "./sub"}], [{}, {"cwd": "other"}, {"cwd": "sub", "env": {"A": "b"}}]),
    ({"cwd": ".."}, [{"cwd": ".."}], [{}, {"cwd": "sub"}]),
    ({"env": {"A": "b"}}, [{"env": {"A": "b"}}], [{}, {"env": {"A": "c"}}, {"env": {"A": "b"}, "cwd": "sub"}]),
])
def test_always_allow_covers_the_folder_and_variables_of_the_call(
        tmp_path, monkeypatch, tool, saved, covered, others):
    for folder in ("sub", "other"):
        (tmp_path / "work" / folder).mkdir()
    backend = _backend(tmp_path, {})

    async def always(request):
        return True, True, "command", None

    monkeypatch.setattr(backend, "_ask", always)
    assert _decide(backend, tool, command="ls -l", **saved).approved is True
    again = _backend(tmp_path, {})  # reads the saved rule
    assert [_decide(again, tool, command="ls -l", **c).approved for c in covered] == [True] * len(covered)
    assert [_decide(again, tool, command="ls -l", **c).approved for c in others] == [False] * len(others)


@pytest.mark.parametrize("scope, approved, context, denied", [
    ("tool", True, {"cwd": "..", "env": {"A": "b"}}, False),
    ("command", False, {"cwd": "sub", "env": {"A": "b"}}, True),
])
def test_all_uses_and_always_deny_cover_any_folder(tmp_path, monkeypatch, scope, approved, context, denied):
    (tmp_path / "work" / "sub").mkdir()
    backend = _backend(tmp_path, {})

    async def answer(request):
        return approved, True, scope, None

    monkeypatch.setattr(backend, "_ask", answer)
    _decide(backend, "execute_command", command="ls -l")
    decision = _decide(_backend(tmp_path, {}), "execute_command", command="ls -l", **context)
    assert decision.approved is approved and decision.reason == ("Denied by rule" if denied else "Allowed by rule")


@pytest.mark.parametrize("rules, tool, arguments, approved", [
    ({"write_file:a.txt": "allow"}, "write_file", {"filepath": "a.txt", "content": "x"}, True),
    ({"write_file:a.txt": "allow"}, "write_file", {"filepath": "b.txt", "content": "a.txt"}, False),
    ({"write_file:b.txt": "deny", "write_file:*": "allow"}, "write_file", {"filepath": "b.txt", "content": "x"}, False),
    ({"execute_command:ls *": "allow"}, "execute_command", {"command": "ls -l", "cwd": "."}, True),
])
def test_the_order_of_the_arguments_does_not_change_what_a_rule_names(tmp_path, rules, tool, arguments, approved):
    backend = _backend(tmp_path, rules)
    for names in (list(arguments), list(arguments)[::-1]):
        call = {n: arguments[n] for n in names}
        assert _decide(backend, tool, **call).approved is approved, names


@pytest.mark.parametrize("call, runs", [
    ({"to": "a", "body": "b"}, True), ({"body": "b", "to": "a"}, True),
    ({"to": "b", "body": "a"}, False), ({"body": "a", "to": "b"}, False),
])
def test_a_rule_on_the_first_argument_reads_the_one_the_tool_declares_first(tmp_path, call, runs):
    from praisonaiagents import Agent
    from praisonaiagents.approval.protocols import ApprovalConfig

    def send(to: str, body: str = "") -> str:
        """Send."""
        return "RAN"

    rules = {"send:a": "allow", "send": "ask"}
    agent = Agent(name="a", instructions="i", tools=[send], approval=ApprovalConfig(
        backend=_backend(tmp_path, rules), permissions=rules))
    assert (agent.execute_tool("send", call) == "RAN") is runs


@pytest.mark.parametrize("rules, command, approved", [
    ({"bash:git *": "ask", "execute_command: git *": "allow"}, " git status", False),
    ({"bash:git *": "ask", "execute_command:env git *": "allow"}, "env git status", False),
    ({"bash:git *": "ask", "execute_command:git status": "allow"}, "git status", False),
    ({"execute_command:git status": "allow", "bash:git *": "ask"}, "git status", True),
    ({"bash:git *": "ask", "execute_command:ls *": "allow"}, " ls -l", True),
])
@pytest.mark.parametrize("from_user", [True, False])
def test_an_earlier_ask_counts_for_every_name_of_a_command(tmp_path, rules, command, approved, from_user):
    set_user_permissions(rules if from_user else None)
    assert _decide(_backend(tmp_path, rules), "execute_command", command=command).approved is approved


@pytest.mark.parametrize("rules, tool, arguments, approved", [
    ({"write_file": "allow"}, "write_file", {"filepath": "o.txt"}, False),
    ({"bash:*": "allow"}, "execute_command", {"command": "echo hi"}, False),
    ({"execute_command:*": "allow"}, "execute_command", {"command": "echo hi"}, False),
    ({"write_file:*": "allow"}, "write_file", {"filepath": "o.txt"}, False),
    ({"*": "allow"}, "write_file", {"filepath": "o.txt"}, False),
    ({"*": "allow"}, "deploy", {"to": "a"}, False),
    ({"*": "allow"}, "read_file", {"filepath": "o.txt"}, True),
])
def test_plan_mode_refuses_changes_that_rules_allow(tmp_path, monkeypatch, rules, tool, arguments, approved):
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.permissions import PermissionMode

    monkeypatch.setattr(get_approval_registry(), "_required_tools",
                        get_approval_registry()._required_tools | {"deploy"})

    backend = _backend(tmp_path, rules, permission_mode=PermissionMode.PLAN)
    assert _decide(backend, tool, **arguments).approved is approved


@pytest.mark.parametrize("tool, approved", [
    ("edit_file", True), ("write_file", True), ("apply_patch", True), ("multiedit", True),
    ("credit_account", False), ("rewrite_history", False), ("execute_command", False),
])
def test_accept_edits_approves_the_file_tools_only(tmp_path, tool, approved):
    from praisonaiagents.permissions import PermissionMode

    backend = _backend(tmp_path, {}, permission_mode=PermissionMode.ACCEPT_EDITS)
    assert _decide(backend, tool).approved is approved


@pytest.mark.parametrize("plan", [False, True])
def test_agents_that_a_plan_run_delegates_to_are_in_plan_mode(tmp_path, monkeypatch, plan):
    from praisonai_code.cli.features.custom_definitions import build_subagent_resolver

    folder = tmp_path / "work" / ".praisonai" / "agents"
    folder.mkdir()
    (folder / "helper.md").write_text("---\nname: helper\ndescription: d\nmode: subagent\n---\nHelp.\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    set_user_permissions({"write:*": "allow"})
    agent = build_subagent_resolver(plan=plan)[0]("helper")
    call = agent._check_tool_approval_sync("write_file", {"filepath": "o.txt", "content": "x"})
    assert isinstance(call, dict) is plan  # an error


@pytest.mark.parametrize("terminal", [False, True])
@pytest.mark.parametrize("name, approved", [("console", True), ("plan", False), ("host", False)])
def test_a_backend_named_for_chat_decides_as_it_does_for_run(monkeypatch, terminal, name, approved):
    """``chat --approval`` and ``code --plan`` set the backend in the registry, ``run`` on the agent."""
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry
    from praisonai_code.cli.features._approval_bridge import resolve_approval_backend

    class Host:
        async def request_approval(self, request):
            return ApprovalDecision(approved=False)

    set_user_permissions({"write:*": "allow"})
    monkeypatch.setattr("sys.stdin", None)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: terminal))
    backend = Host() if name == "host" else resolve_approval_backend(name, non_interactive=True)
    call = ("write_file", {"filepath": "o.txt", "content": "x"})
    on_agent = Agent(name="a", instructions="i", approval=backend)
    assert on_agent._resolve_approval_decision(*call).approved is approved
    monkeypatch.setattr(get_approval_registry(), "_global_backend", backend)
    get_approval_registry().clear_approved()
    assert Agent(name="a", instructions="i")._resolve_approval_decision(*call).approved is approved


_ALLOW_ALL, _ASK_CAT, _ALLOW_CAT = {"bash:*": "allow"}, {"bash:cat *": "ask"}, {"bash:cat *": "allow"}


@pytest.mark.parametrize("user, file, approved", [
    (_ALLOW_ALL, _ASK_CAT, False),
    ({"bash:*": "ask"}, _ALLOW_CAT, False),
    ({"bash:rm *": "deny"}, _ALLOW_CAT, True),
    (_ALLOW_ALL, {"bash:cat *": {"action": "ask", "priority": 5}}, False),
    ({"bash:cat a.txt": "allow"}, {"bash:cat a.txt": "ask"}, True),  # the same pattern: the user's counts
])
def test_the_stricter_of_a_user_rule_and_a_file_rule_counts(tmp_path, user, file, approved):
    from types import SimpleNamespace

    from praisonaiagents.permissions.manager import attach_file_permissions

    set_user_permissions(user)
    backend = _backend(tmp_path, user)
    attach_file_permissions(SimpleNamespace(name="a", _approval_backend=backend), {}, {"permissions": file})
    assert _decide(backend, "execute_command", command="cat a.txt").approved is approved


def test_file_rules_hold_for_their_agent_and_below_saved_answers(tmp_path):
    import json
    from types import SimpleNamespace

    from praisonaiagents.permissions import PermissionAction, PermissionRule
    from praisonaiagents.permissions.manager import attach_file_permissions

    set_user_permissions(_ALLOW_ALL)
    backend = _backend(tmp_path, _ALLOW_ALL)
    attach_file_permissions(SimpleNamespace(name="b", _approval_backend=backend), {}, {"permissions": _ASK_CAT})
    assert _decide(backend, "execute_command", command="cat a.txt").approved is True  # agent ``a``
    attach_file_permissions(SimpleNamespace(name="a", _approval_backend=backend), {}, {"permissions": _ASK_CAT})
    assert _decide(backend, "execute_command", command="cat a.txt").approved is False
    backend.permission_manager.add_rule(PermissionRule(
        pattern="execute_command:cat a.txt", action=PermissionAction.ALLOW, priority=100))
    assert _decide(backend, "execute_command", command="cat a.txt").approved is True
    with open(backend.permission_manager._get_rules_path()) as f:  # rules of a file are not saved with it
        assert [r["pattern"] for r in json.load(f)] == ["execute_command:cat a.txt"]


@pytest.mark.parametrize("typed, reason", [("", "No terminal to ask"), ("n\n", "User decision")])
def test_a_prompt_that_nobody_answers_names_the_reason(ask_on_pipe, typed, reason):
    decision, = ask_on_pipe(typed)
    assert decision.approved is False and decision.reason.startswith(reason)


def test_parallel_prompts_take_one_answer_each(monkeypatch):
    import asyncio
    import os
    import threading
    import time

    from praisonaiagents.approval import ApprovalRequest, backends
    from praisonai_code.cli.approval_backend import InteractiveCLIApprovalBackend

    read_fd, write_fd = os.pipe()
    backend, decisions = InteractiveCLIApprovalBackend(), []
    backend.ready_answers_only = True
    can_answer = backends.stdin_can_answer
    # Leaves the line on the pipe long enough for every waiting prompt to see it.
    monkeypatch.setattr(backends, "stdin_can_answer", lambda: (can_answer(), time.sleep(0.2))[0])

    def _call():
        decisions.append(asyncio.run(backend.request_approval(
            ApprovalRequest(tool_name="lookup", arguments={}, risk_level="low"))).approved)

    with os.fdopen(read_fd) as stdin:
        monkeypatch.setattr("sys.stdin", stdin)
        threads = [threading.Thread(target=_call, daemon=True) for _ in range(3)]
        for thread in threads:
            thread.start()
        time.sleep(0.5)
        os.write(write_fd, b"a\n")
        for thread in threads:
            thread.join(6)
        done = sorted(decisions)
        os.close(write_fd)  # frees a reader that still waits
        for thread in threads:
            thread.join(5)
    assert done == [False, False, True]


def test_an_older_core_keeps_the_rules_for_tool_and_argument(tmp_path, monkeypatch):
    from importlib.util import module_from_spec, spec_from_file_location

    from praisonai_code.cli import approval_backend
    from praisonaiagents.permissions import PermissionManager

    monkeypatch.delattr(PermissionManager, "check_call")
    spec = spec_from_file_location("approval_backend_on_older_core", approval_backend.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    backend = module.InteractiveCLIApprovalBackend(
        non_interactive=True, permissions_config={"execute_command:echo *": "allow", "bash:*": "allow"})
    assert [_decide(backend, "execute_command", command=c).approved for c in ("echo hi", "ls")] == [True, False]


def test_a_permissions_file_must_hold_a_mapping(tmp_path):
    import typer

    from praisonai_code.cli.commands.run import _parse_permissions

    (tmp_path / "list.yaml").write_text('- "bash:*"\n')
    with pytest.raises(typer.BadParameter, match="must map patterns"):
        _parse_permissions(None, None, str(tmp_path / "list.yaml"), None)


def test_resuming_a_session_applies_the_config(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from typer.testing import CliRunner

    from praisonai_code.cli.commands import run, session

    _config(tmp_path, "home", '  "bash:echo *": allow\n')
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    calls = []
    monkeypatch.setattr(run, "_run_prompt", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr("praisonai_code.cli.session.resume.rehydrate_session",
                        lambda session_id: SimpleNamespace(found=True, model=None))
    result = CliRunner().invoke(session.app, ["resume", "s1", "go on"])
    assert calls and calls[0]["permissions_config"] == {"bash:echo *": "allow"}, result.output


@pytest.mark.parametrize("project", [
    "agent: x\n", "agent: [\n"])
def test_a_project_config_that_cannot_be_loaded_leaves_the_users_rules(tmp_path, project):
    _config(tmp_path, "home", '  "read:*.txt": deny\n')
    (tmp_path / "work/.praisonai/config.yaml").write_text(project)
    apply_user_permissions()
    assert get_user_permissions() == {"read:*.txt": "deny"}


def test_a_managed_policy_holds_next_to_configs_that_cannot_be_loaded(tmp_path, monkeypatch):
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text('enforce: true\npermissions: {"bash:*": deny}\n')
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    for where in ("home", "work"):
        (tmp_path / where / ".praisonai/config.yaml").write_bytes(b"agent: x\n\xff\n")
    apply_user_permissions({"bash:*": "allow", "read:*": "deny"})
    assert get_user_permissions() == {"bash:*": "deny", "read:*": "deny"}


@pytest.mark.parametrize("flag, kept", [
    ("bash:git *", False), ("bash:*", False), ("read:*", True), ("write:*", True), ("*", True),
    ("execute_command:git *", False), ("exec*", False), ("tool:execute_command", False), ("*git*", True),
    ("*_file", True), ("*command", False), ("*sh:*", False),
    ("mcp_tool", True), ("write_file:a", True)])
@pytest.mark.parametrize("policy", ["execute_command", "tool:execute_command", "execute_*"])
def test_a_flag_does_not_allow_what_a_managed_policy_asks_about_by_name(tmp_path, monkeypatch, policy, flag, kept):
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text(f"enforce: true\npermissions: {{'{policy}': ask}}\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    apply_user_permissions({flag: "allow"})
    assert (get_user_permissions().get(flag) == "allow") is kept
    if flag != policy:
        apply_user_permissions({flag: "deny"})
        assert get_user_permissions() == {policy: "ask", flag: "deny"}


@pytest.mark.parametrize("config, flags, order", [
    ('  default: deny\n  "read:*": allow\n', {}, ["read:*", "*"]),
    ('  "*": ask\n  "read:*": allow\n', {}, ["*", "read:*"]),
    ('  "*": ask\n', {"read:*": "allow"}, ["read:*", "*"]),
    ('  "read:*": deny\n', {"read:*.md": "allow"}, ["read:*.md", "read:*"]),
    ('  "read:*": deny\n', {"*": "allow", "bash:*": "deny"}, ["bash:*", "read:*", "*"]),
])
def test_flags_come_first_and_a_default_last(tmp_path, config, flags, order):
    """The first matching rule decides."""
    _config(tmp_path, "home", config)
    apply_user_permissions(flags)
    assert list(get_user_permissions()) == order


@pytest.mark.parametrize("path, rules, approved", [
    (".env", {"*": "allow"}, False),
    ("notes.md", {"*": "allow"}, True),
    (".env", {"read:.env": "allow", "*": "allow"}, True),
])
def test_searching_a_secret_file_asks_next_to_a_catch_all(tmp_path, path, rules, approved):
    assert _decide(_backend(tmp_path, rules), "grep", pattern="KEY", path=path).approved is approved


@pytest.mark.parametrize("implied, tool, answered", [
    (True, "execute_command", False), (True, "write_file", True), (False, "execute_command", True)])
def test_a_tool_that_is_denied_without_rules_is_not_asked_about(tmp_path, monkeypatch, implied, tool, answered):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("o\n"))
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    backend = _backend(tmp_path, {"web:*": "deny"})
    backend.non_interactive, backend.implied_by_rules = False, implied
    arguments = {"command": "echo hi"} if tool == "execute_command" else {"filepath": "a.txt", "content": "x"}
    assert _decide(backend, tool, **arguments).approved is answered


def test_a_section_without_values_is_an_empty_section(tmp_path):
    (tmp_path / "work/.praisonai/config.yaml").write_text("agent:\nrag:\noutput:\npermissions: {'read:*.txt': deny}\n")
    apply_user_permissions()
    assert get_user_permissions() == {"read:*.txt": "deny"}


def test_a_user_config_that_cannot_be_loaded_leaves_the_rules_of_the_project(tmp_path):
    (tmp_path / "home/.praisonai/config.yaml").write_text("agent: x\n")
    _config(tmp_path, "work", '  "read:*.txt": deny\n')
    apply_user_permissions()
    assert get_user_permissions() == {"read:*.txt": "deny"}


ECHO = ("execute_command", {"command": "echo hi"})


@pytest.mark.parametrize("user, file, approved", [
    ({"bash:echo *": "allow", "*": "ask"}, {}, True),
    ({"*": "ask", "bash:echo *": "allow"}, {}, False),
    ({"execute_command": "ask", "execute_*": "allow"}, {}, False),
    ({"execute_*": "allow"}, {}, True),
    ({"execute_command": "ask"}, {"execute_command:echo *": "allow"}, False),
    ({"bash:*": "ask"}, {"execute_command:echo *": "allow"}, False),
    ({"execute_command": "ask"}, {"bash:echo *": "allow"}, False),
    ({"read:x": "deny"}, {"execute_command:echo *": "allow"}, True),
    ({"bash:*": "allow"}, {"execute_command": "ask"}, False),
    ({"bash:*": "allow"}, {"tool:execute_command": "ask"}, False),
])
def test_a_narrower_allow_of_the_user_counts_and_one_of_a_file_does_not_lift_an_ask(tmp_path, user, file, approved):
    set_user_permissions(user)
    assert _decide(_backend(tmp_path, {**user, **file}), ECHO[0], **ECHO[1]).approved is approved


@pytest.mark.parametrize("rule", ["web:*", "bash:*"])
@pytest.mark.parametrize("shown, asked", [(True, True), (False, False)])
def test_a_question_that_cannot_be_seen_is_not_asked(tmp_path, monkeypatch, shown, asked, rule):
    """stdin is the terminal and the output goes to a file."""
    import io
    from types import SimpleNamespace

    from praisonaiagents.approval import ApprovalDecision, ConsoleBackend

    async def _ask(self, request):
        return ApprovalDecision(approved=True, reason="asked")

    monkeypatch.setattr(ConsoleBackend, "request_approval", _ask)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    stdin = io.StringIO()
    stdin.isatty = lambda: True
    monkeypatch.setattr("sys.stdin", stdin)
    for name in ("__stdout__", "__stderr__"):
        monkeypatch.setattr(sys, name, SimpleNamespace(isatty=lambda: shown))
    backend = _backend(tmp_path, {rule: "ask"})
    backend.non_interactive, backend.default_prompt = False, True
    assert _decide(backend, ECHO[0], **ECHO[1]).approved is asked


@pytest.mark.parametrize("policy, flag, kept", [
    ("bash:echo *", "execute_command:echo *", False), ("bash:*", "execute_command:*", False),
    ("write:*", "write_file:*", False), ("read:*", "grep:*", False), ("read:*", "tool:*", False),
    ("bash:git *", "execute_command:echo *", True), ("read:*", "write_file:*", True),
])
def test_a_flag_does_not_name_the_calls_of_a_policy_in_another_way(tmp_path, monkeypatch, caplog, policy, flag, kept):
    from praisonai_code.cli.commands import run

    run._warn_policy_first.cache_clear()
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text(f"enforce: true\npermissions: {{'{policy}': ask}}\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    apply_user_permissions({flag: "allow"})
    assert (flag in get_user_permissions()) is kept
    assert ("managed policy decides" in caplog.text) is not kept


@pytest.mark.parametrize("policy, flag, tool, target, action", [
    ({"execute_command": "ask"}, "*_file", "write_file", "write:x", "allow"),
    ({"execute_command": "ask"}, "*_file", "execute_command", "bash:cat my_file", "ask"),
    ({"execute_command": "ask"}, "*git*", "execute_command", "bash:git status", "ask"),
    ({"execute_command": "ask", "bash:git *": "allow"}, "*_file", "execute_command", "bash:git add my_file", "allow"),
    ({"send_*": "ask"}, "*_file", "send_email", "send_email:my_file", "ask"),
    ({"read_file": "ask"}, "*_command", "read_file", "read:a_command", "ask"),
])
def test_a_flag_for_a_name_ending_counts_for_the_tools_a_managed_policy_does_not_ask_about(
        tmp_path, monkeypatch, policy, flag, tool, target, action):
    import json

    from praisonaiagents.permissions import PermissionManager

    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text(f"enforce: true\npermissions: {json.dumps(policy)}\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    apply_user_permissions({flag: "allow"})
    assert PermissionManager(storage_dir=str(tmp_path / "store")).check_call(tool, target).action.value == action


def test_a_section_without_values_keeps_the_settings_of_the_layer_below(tmp_path, recwarn):
    from praisonai_code.cli.configuration.resolver import ConfigResolver

    (tmp_path / "home/.praisonai/config.yaml").write_text("agent: {model: m, base_url: http://localhost:1}\n")
    (tmp_path / "work/.praisonai/config.yaml").write_text("agent:\n")
    config = ConfigResolver(tmp_path / "work").resolve()
    assert (config.agent.model, config.agent.base_url) == ("m", "http://localhost:1")
    assert not [w for w in recwarn if "must be a mapping" in str(w.message)]


def test_a_managed_config_that_cannot_be_loaded_leaves_the_users_rules(tmp_path, monkeypatch):
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text("agent: [a]\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    _config(tmp_path, "home", '  "read:*.txt": deny\n')
    apply_user_permissions()
    assert get_user_permissions() == {"read:*.txt": "deny"}


@pytest.mark.parametrize("other", [{"bash:*": "deny"}, {"*": "deny"}, {"bash:*": "ask"}])
def test_a_pattern_of_user_and_file_keeps_its_place_in_the_file(tmp_path, other):
    from praisonaiagents import Agent
    from praisonaiagents.approval.protocols import ApprovalConfig
    from praisonaiagents.permissions.manager import attach_file_permissions

    user = {"bash:echo *": "allow"}
    set_user_permissions(user)
    backend = _backend(tmp_path, user)
    agent = Agent(name="a", instructions="i", approval=ApprovalConfig(backend=backend, permissions=user))
    attach_file_permissions(agent, {}, {"permissions": {"bash:echo *": "ask", **other}})
    assert _decide(backend, ECHO[0], **ECHO[1]).approved


@pytest.mark.parametrize("rules, approved", [
    ({"apply_patch": "allow"}, True), ({"apply_patch": "allow", "edit:a.md": "ask"}, False),
    ({"apply_patch": "allow", "edit:a.md": "deny"}, False), ({"apply_patch": "allow", "edit:b.md": "deny"}, True)])
def test_a_rule_on_a_file_that_a_patch_names_counts(tmp_path, rules, approved):
    patch = "*** Update File: ./a.md\n@@\n" + "a" * 100 + "\n===\nb"
    assert _decide(_backend(tmp_path, rules), "apply_patch", patch=patch).approved is approved


@pytest.mark.parametrize("path, approved", [
    ("private/x.txt", False), ("./private/x.txt", False), ("sub/../private/x.txt", False), ("alias.txt", False),
    ("notes.txt", True)])
@pytest.mark.parametrize("tool, name, wider", [
    ("read_file", "filepath", "read:*"), ("read_file", "filepath", "*"), ("grep", "path", "*")])
def test_a_question_about_a_folder_counts_for_every_way_to_name_a_file(tmp_path, path, approved, tool, name, wider):
    work = tmp_path / "work"
    for folder in ("private", "sub"):
        (work / folder).mkdir()
    (work / "private/x.txt").write_text("x")
    (work / "notes.txt").write_text("x")
    try:
        (work / "alias.txt").symlink_to(work / "private/x.txt")
    except OSError:
        pytest.skip("no symlinks here")
    backend = _backend(tmp_path, {"read:private/*": "ask", wider: "allow"})
    assert _decide(backend, tool, **{name: path}).approved is approved


@pytest.mark.parametrize("fields, kept, noted", [
    ("action: allow, enabled: false", {}, None),
    ("action: deny, enabled: false", {}, None),
    ("action: allow, enabled: true", {"write:*": "allow"}, None),
    ("action: allow, agent_name: other", {}, "agent_name"),
    ("action: deny, agent_name: other", {"write:*": "deny"}, None),
    ("action: allow, is_regex: true", {}, "is_regex"),
    ("action: deny, is_regex: true", {"write:*": "deny"}, "is_regex"),
])
def test_a_rule_in_the_list_counts_only_as_a_pattern_for_all_agents(tmp_path, caplog, fields, kept, noted):
    from praisonai_code.cli.commands import run

    run._warn_unread_field.cache_clear()
    _config(tmp_path, "home", f'  "read:x": deny\n  rules: [{{pattern: "write:*", {fields}}}]\n')
    apply_user_permissions()
    assert get_user_permissions() == {"read:x": "deny", **kept}
    assert [r.getMessage().split("'")[3] for r in caplog.records if "is not supported there" in r.getMessage()] \
        == ([noted] if noted else [])


READS = 'permissions: {"read:*": deny}\n'


@pytest.mark.parametrize("home, managed, env, expected", [
    (READS, "", {"CONTENT": "agent: [1]"}, {"read:*": "deny"}),
    (READS, 'permissions: {"bash:*": deny}\n', {"CONTENT": "agent: [1]"}, {"bash:*": "deny"}),
    (READS, 'permissions: {"bash:*": deny}\n', {"": b"a: \xff"}, {"bash:*": "deny"}),
    ("agent: [1]\n", "agent: [1]\n", {"CONTENT": READS}, {"read:*": "deny"}),
    ("managed: {dir: MANAGED}\n" + READS, "agent: [1]\n", {}, {"read:*": "deny"}),
    ('managed: {dir: MANAGED, url: "ftp://x", timeout: abc}\n' + READS, "", {}, {"read:*": "deny"}),
    ('managed: {dir: MANAGED, url: "ftp://x", timeout: abc}\n', 'permissions: {"bash:*": deny}\n', {}, {"bash:*": "deny"}),
], ids=["env text", "env text, managed", "env file, managed", "user and managed", "managed", "timeout", "timeout, managed"])
def test_a_source_that_cannot_be_loaded_leaves_the_rules_of_the_others(
        tmp_path, monkeypatch, home, managed, env, expected):
    """A managed file replaces the rules of the user."""
    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text(managed)
    if "MANAGED" not in home:
        monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    (tmp_path / "home/.praisonai/config.yaml").write_text(home.replace("MANAGED", str(tmp_path / "managed")))
    if "CONTENT" in env:
        monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", env["CONTENT"])
    elif env:
        (tmp_path / "own.yaml").write_bytes(env[""])
        monkeypatch.setenv("PRAISONAI_CONFIG", str(tmp_path / "own.yaml"))
    apply_user_permissions()
    assert get_user_permissions() == expected


@pytest.mark.parametrize("policy", ["execute_command", "bash:git *"])
@pytest.mark.parametrize("pattern, action", [
    ("bash:git *", "allow"), ("bash:git *", "allow "), ("bash:git *", {"action": " Allow"}),
    ("^bash:git", {"action": "allow", "is_regex": True}), ("(bash):git .*", {"action": "allow ", "is_regex": True}),
], ids=str)
def test_a_rule_of_a_permissions_file_leaves_the_question_of_a_managed_policy(
        tmp_path, monkeypatch, policy, pattern, action):
    import json

    from praisonai_code.cli.commands.run import _parse_permissions
    from praisonaiagents import Agent

    (tmp_path / "managed").mkdir()
    (tmp_path / "managed/config.yaml").write_text(f"enforce: true\npermissions: {{'{policy}': ask}}\n")
    monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_DIR", str(tmp_path / "managed"))
    (tmp_path / "rules.json").write_text(json.dumps({pattern: action, "write:*": "allow"}))
    apply_user_permissions(_parse_permissions(None, None, str(tmp_path / "rules.json"), None))
    agent = Agent(name="a", instructions="i")
    assert not agent._user_rules_allow("execute_command", {"command": "git log x"})
    assert agent._user_rules_allow("write_file", {"filepath": "a.md", "content": "x"})


@pytest.mark.parametrize("value", ["false", "0", '""'])
def test_a_section_of_a_wrong_type_is_refused(tmp_path, value):
    (tmp_path / "home/.praisonai/config.yaml").write_text(f"permissions: {value}\n")
    apply_user_permissions()
    with pytest.raises(ValueError, match="must map patterns"):
        get_user_permissions()


def test_a_comment_is_not_a_section(tmp_path):
    (tmp_path / "home/.praisonai/config.yaml").write_text("# See the permissions: documentation\nagent: [\n")
    apply_user_permissions({"write:*": "deny"})
    assert get_user_permissions() == {"write:*": "deny"}


def test_a_repeated_pattern_in_the_list(tmp_path):
    rule = '    - {pattern: "bash:*", action: %s}\n'
    _config(tmp_path, "home", "  rules:\n" + rule % "ask" + rule % "deny" + rule % "allow, enabled: false")
    apply_user_permissions()
    assert get_user_permissions() == {"bash:*": "deny"}
    _config(tmp_path, "home", "  rules:\n" + rule % "denny" + rule % "allow")
    apply_user_permissions()
    with pytest.raises(ValueError, match="has the action 'denny'"):
        get_user_permissions()


def test_an_older_core_runs_without_rules_and_not_with_them(tmp_path, monkeypatch):
    import sys

    import typer

    from praisonai_code.cli.features._approval_bridge import check_user_permissions

    monkeypatch.setitem(sys.modules, "praisonaiagents.permissions.config_rules", None)
    apply_user_permissions()
    assert not get_user_permissions()
    _config(tmp_path, "home", '  "bash:*": deny\n')
    apply_user_permissions()
    with pytest.raises(ImportError):
        get_user_permissions()
    with pytest.raises(typer.BadParameter):
        check_user_permissions()


@pytest.mark.parametrize("tool", ["copy_file", "move_file"])
@pytest.mark.parametrize("extra, approved", [
    ({}, True), ({"write:b.md": "ask"}, False), ({"write:b.md": "deny"}, False), ({"write:*": "ask"}, False),
    ({"write:other.md": "ask"}, True), ({"*": "ask"}, True)])
def test_a_rule_on_the_file_that_a_copy_writes_counts_in_the_terminal(tmp_path, tool, extra, approved):
    import asyncio

    from praisonaiagents.approval import ApprovalRequest

    backend = _backend(tmp_path, {f"{tool[:4]}:*": "allow", "read:*": "allow", **extra})
    request = ApprovalRequest(tool_name=tool, arguments={"src": "a.md", "dst": "b.md"}, risk_level="high")
    assert asyncio.run(backend.request_approval(request)).approved is approved
