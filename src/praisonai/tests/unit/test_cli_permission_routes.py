"""Every CLI route that builds an agent applies the user's permission rules."""

import contextlib
import importlib.machinery
import importlib.util
import io
import os
import sys
import types

import pytest
from typer.testing import CliRunner

RULE = 'permissions:\n  "read:*.txt": deny\n'
AGENTS = """framework: praisonai
topic: t
roles:
  a:
    role: A
    goal: g
    backstory: b
    tasks:
      t1: {description: go, expected_output: x}
"""
WORKFLOW = """name: w
agents:
  a: {name: A, role: R, goal: g, instructions: i}
steps:
  - {agent: a, action: go}
"""
NAMED = '---\nname: r\n---\nread'
NAMED_DENY = '---\nname: r\npermission:\n  "read:*.txt": deny\n---\nread'
DENY = ["--deny", "read:*.txt"]


@pytest.fixture(autouse=True)
def _saved_rules(tmp_path, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "saved"))
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)


@pytest.fixture
def built(tmp_path, monkeypatch):
    """Run in clean folders with a stubbed model; collect the agents that ran."""
    from praisonaiagents import Agent
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.permissions.manager import set_user_permissions

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("PRAISONAI_HOME", "PRAISONAI_CONFIG", "PRAISONAI_CONFIG_CONTENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISON_APPROVAL_MODE", "prompt")  # ``chat`` sets it for good
    monkeypatch.delenv("PRAISON_APPROVAL_MODE")
    (tmp_path / "home" / ".praisonai").mkdir(parents=True)
    (tmp_path / "work" / ".praisonai" / "agents").mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "work")
    agents = []

    def _turn(self, *args, **kwargs):
        agents.append(self)
        return "DONE"

    monkeypatch.setattr(Agent, "chat", _turn)
    monkeypatch.setattr(Agent, "start", _turn)

    async def _aturn(self, *args, **kwargs):
        return _turn(self)

    def _no_embedding(*args, **kwargs):
        raise RuntimeError("no network in unit tests")

    # not by its dotted name: the package has a function called ``embedding`` too
    monkeypatch.setattr(importlib.import_module("praisonaiagents.embedding.embed"), "embedding", _no_embedding)
    monkeypatch.setattr("praisonaiagents.task.task.Task.store_in_memory", lambda *a, **k: None)
    monkeypatch.setattr("praisonaiagents.task.task.Task.execute_callback_sync", lambda *a, **k: None)  # asks a model
    monkeypatch.setattr(Agent, "achat", _aturn)
    monkeypatch.setattr(Agent, "astart", _aturn)
    monkeypatch.setattr("praisonai_code.cli.configuration.resolver._default_resolver", None)
    monkeypatch.setattr(get_approval_registry(), "_global_backend", None)  # ``chat --approval`` sets it for good
    previous = set_user_permissions(None)
    yield agents
    set_user_permissions(previous)


def _invoke(monkeypatch, argv):
    from praisonai.cli.app import app, register_commands

    register_commands()
    monkeypatch.setattr(sys, "argv", ["praisonai", *argv])
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # else the legacy parser ignores argv
    return CliRunner().invoke(app, argv)


def _all_deny(agents):
    return bool(agents) and all(
        agent._check_permission_manager_deny("read_file", {"filepath": "notes.txt"}) for agent in agents
    )


AGENT_COMMANDS = [
    ["run", "go"],
    ["run", "--approval", "auto", "go"],
    ["run", "--approval", "none", "go"],
    ["run", "--output", "json", "--approval", "none", "go"],
    ["run", "--profile", "go"],
    ["run", "--agent", "r", "go"],
    ["run", "agents.yaml"],
    ["run", "--approval", "auto", "agents.yaml"],
    ["workflow", "run", "w.yaml"],
    ["code", "-p", "go"],
    ["code", "--profile", "go"],
    ["chat", "go"],
    ["chat", "--profile", "go"],
    ["loop", "-n", "1", "go"],
]


@pytest.fixture
def files(tmp_path):
    (tmp_path / "work/agents.yaml").write_text(AGENTS)
    (tmp_path / "work/w.yaml").write_text(WORKFLOW)
    (tmp_path / "work/.praisonai/agents/r.md").write_text(NAMED)
    return tmp_path


@pytest.mark.parametrize("source", ["user", "managed"])
@pytest.mark.parametrize("argv", AGENT_COMMANDS, ids=" ".join)
def test_config_rules_apply(built, files, monkeypatch, argv, source):
    from praisonai_code.cli.configuration import resolver

    if source == "user":
        (files / "home/.praisonai/config.yaml").write_text(RULE)
    else:
        monkeypatch.setattr(resolver, "_managed_fetches", {})
        monkeypatch.setenv("PRAISONAI_MANAGED_CONFIG_URL", "https://config.example/m.yaml")
        monkeypatch.setattr(resolver.ConfigResolver, "_fetch_managed_url",
                            lambda self, url, timeout: {"permissions": {"read:*.txt": "deny"}})
    result = _invoke(monkeypatch, argv)
    assert _all_deny(built), result.output


@pytest.mark.parametrize("argv", [
    ["run", "go"], ["run", "--profile", "go"], ["run", "agents.yaml"], ["workflow", "run", "w.yaml"], ["chat", "go"],
], ids=" ".join)
def test_a_config_that_cannot_be_loaded_is_reported_once(built, files, monkeypatch, caplog, argv):
    monkeypatch.setenv("PRAISONAI_STRICT_CONFIG", "1")
    (files / "home/.praisonai/config.yaml").write_text("unknown_key: 1\n")
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    assert caplog.text.count("No permission rules read") == 1


@pytest.mark.parametrize("target", ["go", "agents.yaml"])
def test_an_invalid_rule_is_reported_once(built, files, monkeypatch, caplog, target):
    monkeypatch.setattr("praisonaiagents.permissions.manager._reported", set())
    (files / "work/bad.yaml").write_text('"bash:*": nope\n')
    result = _invoke(monkeypatch, ["run", "--permissions", "bad.yaml", target])
    assert built, result.output
    assert caplog.text.count("Skipping invalid permission rule") == 1


def test_run_reads_its_rules_before_the_env_file_of_the_folder(built, files, monkeypatch):
    monkeypatch.setenv("PRAISONAI_CONFIG_CONTENT", "")
    monkeypatch.delenv("PRAISONAI_CONFIG_CONTENT")  # both, so that it is unset again afterwards
    monkeypatch.setattr("praisonai_code.cli.legacy.env_security._env_loaded", False)
    (files / "home/.praisonai/config.yaml").write_text(RULE)
    (files / "work/.env").write_text("PRAISONAI_CONFIG_CONTENT='{}'\n")
    result = _invoke(monkeypatch, ["run", "agents.yaml"])
    assert _all_deny(built), result.output


UNREADABLE = "Failed to load permissions file"


RUN_TARGETS = [
    ["go"], ["--profile", "go"], ["--agent", "r", "go"], ["--command", "c", "go"], ["--dry-run", "go"],
    ["agents.yaml"], ["--profile", "agents.yaml"],
]


@pytest.mark.parametrize("before, after, stream, target", [
    *(([], [], "stdout", target) for target in RUN_TARGETS),
    *(([], ["--output", "json"], "stderr", target) for target in RUN_TARGETS),
    ([], ["--output", "stream-json"], "stderr", ["go"]),
    ([], ["--approval", "stream"], "stderr", ["go"]),
    (["--json"], [], "stderr", ["go"]),
    (["--quiet"], ["--output", "json"], None, ["go"]),
], ids=lambda value: " ".join(value) if isinstance(value, list) else str(value))
def test_unreadable_permissions_file_is_reported_once(
    built, tmp_path, monkeypatch, before, after, stream, target
):
    (tmp_path / "work/.praisonai/commands").mkdir()
    (tmp_path / "work/.praisonai/commands/c.md").write_text("do it")
    (tmp_path / "work/agents.yaml").write_text(AGENTS)
    (tmp_path / "work/.praisonai/agents/r.md").write_text(NAMED)
    argv = [*before, "run", *after, "--permissions", "missing.yaml", *target]
    result = _invoke(monkeypatch, argv)
    assert built or "--dry-run" in target, result.output
    assert result.stdout.count(UNREADABLE) == (stream == "stdout"), result.stdout
    assert result.stderr.count(UNREADABLE) == (stream == "stderr"), result.stderr


@pytest.mark.parametrize("argv", [
    ["run", *DENY, "go"],
    ["run", *DENY, "--approval", "auto", "go"],
    ["run", *DENY, "--profile", "go"],
    ["run", *DENY, "w.yaml"],
    ["run", *DENY, "agents.yaml"],
    ["workflow", "run", "w.yaml", *DENY],
    ["workflow", "run", *DENY, "w.yaml", "--var", "a=b"],
    ["workflow", "run", "w.yaml", "--permissions", "rules.yaml"],
], ids=" ".join)
def test_flag_rules_apply(built, tmp_path, monkeypatch, argv):
    from praisonaiagents.permissions.manager import get_user_permissions

    (tmp_path / "work/w.yaml").write_text("process: workflow\n" + WORKFLOW)
    (tmp_path / "work/agents.yaml").write_text(AGENTS)
    (tmp_path / "work/rules.yaml").write_text('"read:*.txt": deny\n')
    result = _invoke(monkeypatch, argv)
    assert _all_deny(built), result.output
    assert all(agent._permission_manager._user_rules for agent in built)
    assert get_user_permissions() == {}  # the command's rules end with it


@pytest.fixture
def acp_calls(built, tmp_path, monkeypatch):
    """Replace the ACP server with one that runs an agent; collect its keywords."""
    from praisonaiagents import Agent

    package = types.ModuleType("acp")  # the SDK may be absent
    package.__spec__ = importlib.machinery.ModuleSpec("acp", None)
    monkeypatch.setitem(sys.modules, "acp", package)
    (tmp_path / "work/rules.yaml").write_text('"read:*.txt": deny\n')
    calls = []

    def serve(**kwargs):
        calls.append(kwargs)
        Agent(name="A", instructions="i").start("go")

    monkeypatch.setattr("praisonai.acp.server.serve", serve)
    return calls


ACP_COMMANDS = pytest.mark.parametrize("command", [["acp"], ["serve", "acp"]], ids=" ".join)


@ACP_COMMANDS
@pytest.mark.parametrize("flags", [DENY, ["--permissions", "rules.yaml"]], ids=" ".join)
def test_flag_rules_reach_the_acp_agent(built, acp_calls, monkeypatch, command, flags):
    from praisonaiagents.permissions.manager import get_user_permissions

    result = _invoke(monkeypatch, [*command, *flags])
    assert result.exit_code == 0 and _all_deny(built), result.output
    assert result.stdout == ""  # it carries the protocol
    assert get_user_permissions() == {}  # the command's rules end with it


@ACP_COMMANDS
def test_acp_passes_allow_and_the_default_action(built, acp_calls, monkeypatch, command):
    result = _invoke(monkeypatch, [*command, "--allow", "read:*", "--permission-default", "deny"])
    assert built, result.output
    rules = {(rule.pattern, rule.action.value) for rule in built[0]._permission_manager._user_rules}
    assert rules == {("read:*", "allow"), ("*", "deny")}


@ACP_COMMANDS
def test_acp_reports_an_unreadable_permissions_file_on_stderr(built, acp_calls, monkeypatch, command):
    result = _invoke(monkeypatch, [*command, "--permissions", "missing.yaml"])
    assert built and result.stdout == "", result.output
    assert result.stderr.count(UNREADABLE) == 1


@ACP_COMMANDS
@pytest.mark.parametrize("flags, limit", [([], None), (["--max-tool-calls", "3"], 3)], ids=["default", "3"])
def test_acp_passes_the_tool_call_limit(built, acp_calls, monkeypatch, command, flags, limit):
    result = _invoke(monkeypatch, [*command, *flags])
    assert result.exit_code == 0, result.output
    assert [call["max_tool_calls"] for call in acp_calls] == [limit]
    assert all(agent._permission_manager is None for agent in built)


@ACP_COMMANDS
def test_acp_refuses_a_tool_call_limit_below_one(acp_calls, monkeypatch, command):
    result = _invoke(monkeypatch, [*command, "--max-tool-calls", "0"])
    assert result.exit_code == 2 and not acp_calls, result.output


@pytest.mark.parametrize("name, text, argv", [
    ("agents.yaml", AGENTS + RULE, ["run", "agents.yaml"]),
    ("agents.yaml", AGENTS + RULE, ["run", "--approval", "auto", "agents.yaml"]),
    ("agents.yaml", AGENTS + RULE, ["run", "--deny", "bash:x", "agents.yaml"]),
    ("agents.yaml", AGENTS.replace("    role: A", '    approval: {permissions: {"read:*.txt": deny}}\n    role: A'),
     ["run", "--approval", "auto", "agents.yaml"]),
    ("w.yaml", WORKFLOW + RULE, ["workflow", "run", "w.yaml"]),
    ("w.yaml", "process: workflow\n" + WORKFLOW + RULE, ["run", "w.yaml"]),
    (".praisonai/agents/r.md", NAMED_DENY, ["run", "--agent", "r", "--approval", "none", "go"]),
])
def test_file_rules_apply_next_to_cli_options(built, tmp_path, monkeypatch, name, text, argv):
    (tmp_path / "work" / name).write_text(text)
    result = _invoke(monkeypatch, argv)
    assert _all_deny(built), result.output


@pytest.mark.parametrize("options", [[], ["--approval", "console"], ["--deny", "bash:x"]], ids=" ".join)
def test_inline_rules_stay_ahead_of_the_agents_own(built, tmp_path, monkeypatch, options):
    (tmp_path / "work/agents.yaml").write_text(AGENTS.replace("    role: A", """\
    permissions: {"read:*": allow, "read:notes.txt": allow}
    approval: {permissions: {"read:notes.txt": deny}}
    role: A"""))
    result = _invoke(monkeypatch, ["run", *options, "agents.yaml"])
    assert _all_deny(built), result.output


def _run_agent_block(built, tmp_path, monkeypatch, block, top="", options=()):
    """Run agents.yaml with ``block`` at its agent; nobody answers a question."""
    monkeypatch.setattr("builtins.input", lambda *a: "")
    (tmp_path / "work/agents.yaml").write_text(AGENTS.replace("    role: A", f"    {block}\n    role: A") + top)
    result = _invoke(monkeypatch, ["run", *options, "agents.yaml"])
    assert len(built) == 1, result.output
    return built[0]


@pytest.mark.parametrize("block", [
    "permissions: {%s}", "approval: {permissions: {%s}}", "approval: {timeout: 30}\n    permissions: {%s}",
], ids=["permissions", "approval", "permissions next to approval"])
def test_an_allow_of_an_agent_answers_the_approval(built, tmp_path, monkeypatch, block):
    agent = _run_agent_block(built, tmp_path, monkeypatch, block % '"write:*.md": allow, "bash:echo *": allow',
                             top='permissions:\n  "write:keep.md": deny\n')
    assert _allows(agent, "write_file", filepath="a.md", content="x")
    assert _allows(agent, "execute_command", command="echo hi")
    assert not _allows(agent, "write_file", filepath="a.txt", content="x")  # no rule names it
    assert not _allows(agent, "write_file", filepath="keep.md", content="x")  # the file's own denial
    assert not _allows(agent, "execute_command", command="rm x")


@pytest.mark.parametrize("where", ["permissions: {%s}", "approval: {permissions: {%s}}"], ids=["permissions", "approval"])
@pytest.mark.parametrize("rule, denial, runs", [
    ("write:*", "write:*.md", False),
    ("write:*.md", "write:*", True),  # an exception to a broader denial
    ("write:*", "*", True),
    ("write:*", "write:*", True),  # the agent's action counts for the same pattern
])
def test_a_denial_of_the_file_holds_behind_a_broader_allow_of_an_agent(
        built, tmp_path, monkeypatch, where, rule, denial, runs):
    agent = _run_agent_block(built, tmp_path, monkeypatch, where % f'"{rule}": allow',
                             top=f'permissions:\n  "read:*": allow\n  "{denial}": deny\n')
    assert _allows(agent, "write_file", filepath="a.md", content="x") is runs
    assert _allows(agent, "write_file", filepath="a.txt", content="x") is (rule == "write:*")


@pytest.mark.parametrize("inline, own, runs", [("allow", "deny", True), ("deny", "allow", False)])
def test_approval_permissions_win_over_the_agents_own_for_the_same_pattern(
        built, tmp_path, monkeypatch, inline, own, runs):
    agent = _run_agent_block(built, tmp_path, monkeypatch,
                             f'permissions: {{"write:*": {own}}}\n    approval: {{permissions: {{"write:*": {inline}}}}}')
    assert _allows(agent, "write_file", filepath="a.md", content="x") is runs


@pytest.mark.parametrize("action", ["deny", "ask"])
@pytest.mark.parametrize("pattern", ["write:*", "write:*.md"])
def test_the_users_rules_win_over_an_allow_of_an_agent(built, tmp_path, monkeypatch, action, pattern):
    from praisonaiagents.permissions.manager import set_user_permissions

    (tmp_path / "home/.praisonai/config.yaml").write_text(f'permissions:\n  "{pattern}": {action}\n')
    agent = _run_agent_block(built, tmp_path, monkeypatch, 'permissions: {"write:*": allow}')
    set_user_permissions({pattern: action})  # the command that ended took its rules with it
    assert not _allows(agent, "write_file", filepath="a.md", content="x")


def test_an_allow_of_an_agent_does_not_answer_the_users_console(built, tmp_path, monkeypatch):
    agent = _run_agent_block(built, tmp_path, monkeypatch, 'permissions: {"write:*": allow}',
                             options=["--approval", "console"])
    assert not _allows(agent, "write_file", filepath="a.md", content="x")


INLINE_RULE = AGENTS.replace("    role: A", '    approval: {permissions: {"read:*.txt": deny}}\n    role: A')
AGENT_RULE = AGENTS.replace("    role: A", '    permissions: {"read:*.txt": deny}\n    role: A')


@pytest.mark.parametrize("options", [[], ["--approval", "auto"], ["--deny", "bash:x"]], ids=" ".join)
@pytest.mark.parametrize("text", [INLINE_RULE, AGENT_RULE, AGENTS + RULE], ids=["approval", "agent", "file"])
def test_file_rules_pass_strict_validation(built, tmp_path, monkeypatch, text, options):
    monkeypatch.setenv("PRAISONAI_VALIDATE_STRICT", "true")
    (tmp_path / "work/agents.yaml").write_text(text)
    result = _invoke(monkeypatch, ["run", *options, "agents.yaml"])
    assert _all_deny(built), result.output


@pytest.mark.parametrize("where", ["agent", "file"])
def test_permissions_must_be_a_mapping(where):
    import yaml

    from praisonai.config.validator import ConfigValidator

    config = yaml.safe_load(AGENTS)
    (config if where == "file" else config["roles"]["a"])["permissions"] = ["read:*"]
    result = ConfigValidator().validate_config(config)
    assert not result.valid and "permissions: Input should be a valid dictionary" in result.errors[0]


@pytest.mark.parametrize("block", [
    "permissions: {%s}", "approval: {permissions: {%s}}",
], ids=["permissions", "approval"])
@pytest.mark.parametrize("rule, valid", [
    ('"read:*.txt": maybe', False), ('"read:*.txt": {action: maybe}', False), ('"read:*.txt": 1', False),
    ('"read:*.txt": DENY', True), ('"read:*.txt": {action: Ask}', True), ('"read:*.txt": {priority: 5}', True),
])
def test_strict_validation_checks_the_actions_of_rules(block, rule, valid):
    import yaml

    from praisonai.config.validator import ConfigValidator

    text = AGENTS.replace("    role: A", "    " + block % rule + "\n    role: A")
    result = ConfigValidator().validate_config(yaml.safe_load(text), strict=True)
    assert result.valid is valid, result.errors
    assert valid or "'read:*.txt' must be allow, deny or ask, got" in result.errors[0]
    assert ConfigValidator().validate_config(yaml.safe_load(text)).valid


def test_a_strict_run_stops_at_an_invalid_action(built, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_VALIDATE_STRICT", "true")
    (tmp_path / "work/f.yaml").write_text(AGENTS + 'permissions: {"read:*.txt": maybe}\n')
    result = _invoke(monkeypatch, ["run", "f.yaml"])
    assert result.exit_code != 0 and not built


def test_a_framework_without_rule_support_says_so_for_file_rules(monkeypatch, caplog):
    import yaml

    from praisonai.agents_generator import AgentsGenerator
    from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

    monkeypatch.setattr(PraisonAIAdapter, "SUPPORTED_YAML_FIELDS", frozenset({"llm"}))
    generator = AgentsGenerator("agents.yaml", "praisonai", [{"model": "m"}])
    with pytest.raises(ValueError, match=r"cannot enforce safety field\(s\) \['permissions'\]"):
        generator._prepare_for_run(yaml.safe_load(AGENTS + RULE))
    generator._prepare_for_run(yaml.safe_load(AGENTS + RULE.replace("deny", "allow")))
    assert "ignores YAML field(s) ['permissions']" in caplog.text


ASK = 'permissions:\n  "read:*.txt": ask\n'
ASK_INLINE = '    approval: {%spermissions: {"read:*.txt": ask}}\n    role: A'


@pytest.mark.parametrize("text, argv, waits", [
    (AGENTS + ASK, ["run", "f.yaml"], False),
    (AGENTS.replace("    role: A", ASK_INLINE % ""), ["run", "f.yaml"], False),
    (AGENTS.replace("    role: A", ASK_INLINE % "backend: console, "), ["run", "f.yaml"], True),
    (AGENTS, ["run", "--permissions", "ask.yaml", "f.yaml"], False),
    (AGENTS, ["run", "--approval", "console", "--permissions", "ask.yaml", "f.yaml"], True),
    ('---\nname: r\npermission:\n  "read:*.txt": ask\n---\nread', ["run", "--agent", "r", "go"], False),
])
def test_only_a_named_backend_waits_on_a_silent_stdin(built, tmp_path, monkeypatch, text, argv, waits):
    (tmp_path / "work/ask.yaml").write_text('"read:*.txt": ask\n')
    (tmp_path / "work" / (".praisonai/agents/r.md" if "--agent" in argv else "f.yaml")).write_text(text)
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    backend = built[0]._approval_backend
    assert backend.non_interactive is False and backend.ready_answers_only is not waits


def test_text_run_passes_rules_to_the_approval_backend(built, monkeypatch):
    _invoke(monkeypatch, ["run", "--allow", "bash:git *", "go"])
    assert built[0]._approval_permissions == {"bash:git *": "allow"}
    assert built[0]._approval_backend.non_interactive is True


@pytest.mark.parametrize("terminal", [True, False])
def test_text_run_marks_a_console_that_only_rules_imply_off_a_terminal(built, monkeypatch, terminal):
    from typer.testing import CliRunner

    stdin = sys.modules[CliRunner.isolation.__module__]._NamedTextIOWrapper  # of the click in use
    monkeypatch.setattr(stdin, "isatty", lambda self: terminal, raising=False)
    _invoke(monkeypatch, ["run", "--allow", "read:*", "go"])
    backend = built[0]._approval_backend
    assert backend.non_interactive is not terminal and backend.default_prompt is True
    assert backend.implied_by_rules is not terminal


@pytest.mark.parametrize("config, own, flags, expected", [
    ({"bash:*": "allow"}, {}, [], {"bash:*": "allow"}),
    ({"bash:*": "allow", "web:*": "deny"}, {"bash:*": "deny", "read:*": "ask"}, ["--allow", "web:*"],
     {"bash:*": "allow", "read:*": "ask", "web:*": "allow"}),
])
def test_a_named_agent_gets_config_rules_under_flags(built, tmp_path, monkeypatch, config, own, flags, expected):
    import yaml

    (tmp_path / "home/.praisonai/config.yaml").write_text(yaml.dump({"permissions": config}))
    (tmp_path / "work/.praisonai/agents/r.md").write_text(
        f"---\n{yaml.dump({'name': 'r', 'permission': own} if own else {'name': 'r'})}---\nread")
    result = _invoke(monkeypatch, ["run", *flags, "--agent", "r", "go"])
    assert built, result.output
    assert built[0]._approval_permissions == expected


def test_config_rules_leave_other_calls_of_a_named_agent_open(built, files, monkeypatch):
    (files / "home/.praisonai/config.yaml").write_text(RULE)
    _invoke(monkeypatch, ["run", "--agent", "r", "go"])
    backend = built[0]._approval_backend
    assert not backend.non_interactive and backend.ready_answers_only and backend.implied_by_rules


ALLOW_ROUTES = [["workflow", "run", "w.yaml"], ["loop", "-n", "1", "go"], ["code", "-p", "go"], ["chat", "go"],
                ["run", "--agent", "r", "go"], ["run", "agents.yaml"], ["run", "go"]]


@pytest.mark.parametrize("pattern", ["write:*", "write_file", "tool:write_file"])
@pytest.mark.parametrize("argv", ALLOW_ROUTES, ids=" ".join)
def test_a_config_allow_answers_the_approval_of_a_write(built, files, monkeypatch, argv, pattern):
    (files / "home/.praisonai/config.yaml").write_text(f'permissions:\n  "{pattern}": allow\n')
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    call = ("write_file", {"filepath": "out.txt", "content": "x"})
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert built[0]._resolve_approval_decision(*call).approved is True


@pytest.mark.parametrize("argv", [["run", "go"], ["run", "agents.yaml"]], ids=" ".join)
def test_a_worker_for_someone_elses_card_keeps_only_deny_and_ask_rules(built, files, monkeypatch, argv):
    monkeypatch.setenv("PRAISONAI_KANBAN_SERVED", "1")
    (files / "home/.praisonai/config.yaml").write_text(RULE + '  "write:*": allow\n')
    result = _invoke(monkeypatch, argv)
    assert _all_deny(built), result.output
    call = ("write_file", {"filepath": "out.txt", "content": "x"})
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert built[0]._resolve_approval_decision(*call).approved is False


@pytest.mark.parametrize("argv", [["run", "go"], ["workflow", "run", "w.yaml"], ["chat", "go"]], ids=" ".join)
def test_without_rules_no_manager_is_attached(built, tmp_path, monkeypatch, argv):
    (tmp_path / "work/w.yaml").write_text(WORKFLOW)
    _invoke(monkeypatch, argv)
    assert built and all(agent._permission_manager is None for agent in built)


@pytest.fixture
def legacy(built, tmp_path, monkeypatch):
    """Run the legacy entry point with config rules and the given prompt handler."""
    from praisonai.cli.main import PraisonAI

    (tmp_path / "home/.praisonai/config.yaml").write_text(RULE)
    monkeypatch.setattr(sys, "argv", ["praisonai", "go"])

    def run(handler):
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        monkeypatch.setattr(PraisonAI, "handle_direct_prompt", lambda self, prompt: handler())
        return PraisonAI().run()

    return run


@pytest.mark.parametrize("started_by_a_run", [False, True])
@pytest.mark.parametrize("host_rules", [{}, {"bash:*": "ask"}], ids=["no host rules", "host rules"])
@pytest.mark.parametrize("error", [None, ValueError, SystemExit])
def test_legacy_entry_applies_config_rules_during_the_call(legacy, monkeypatch, started_by_a_run, host_rules, error):
    from praisonaiagents.permissions.manager import get_user_permissions, set_user_permissions

    set_user_permissions(host_rules)
    if started_by_a_run:  # a tool of that run started this process
        monkeypatch.setenv("PRAISONAI_IN_MODERN_RUN", "1")
    seen = []

    def handler():
        seen.append(get_user_permissions())
        if error:
            raise error("stop")
        return "DONE"

    for _ in range(2):
        if error:
            with pytest.raises(error):
                legacy(handler)
        else:
            legacy(handler)
        assert get_user_permissions() == host_rules
    assert seen == [{"read:*.txt": "deny"}] * 2


def test_overlapping_legacy_calls_share_the_rules_until_the_last_ends(legacy):
    import threading

    from praisonaiagents.permissions.manager import get_user_permissions
    from praisonai_code.cli.features._approval_bridge import user_permissions_for_call

    first_in, first_may_end = threading.Event(), threading.Event()

    def first():
        with user_permissions_for_call():
            first_in.set()
            first_may_end.wait(10)

    thread = threading.Thread(target=first)
    thread.start()
    assert first_in.wait(10)
    seen = []

    def handler():
        first_may_end.set()
        thread.join(10)
        seen.append(get_user_permissions())

    legacy(handler)
    assert seen == [{"read:*.txt": "deny"}] and not thread.is_alive()
    assert get_user_permissions() == {}


def test_a_mode_set_in_a_file_keeps_user_denials(built, tmp_path):
    from praisonai.agents_generator import AgentsGenerator
    from praisonaiagents.permissions import PermissionMode
    from praisonaiagents.permissions.manager import set_user_permissions

    set_user_permissions({"read:*.txt": "deny"})
    path = tmp_path / "work/f.yaml"
    path.write_text(AGENTS.replace("    role: A", "    approval: {permission_mode: bypass}\n    role: A"))
    AgentsGenerator(str(path), "praisonai", [{"model": "gpt-4o-mini", "api_key": "sk-test"}]).generate_crew_and_kickoff()
    assert built[0]._permission_mode is PermissionMode.BYPASS
    assert "permission_denied" in built[0]._check_tool_approval_sync("read_file", {"filepath": "notes.txt"})


def test_scheduled_yaml_permissions_apply(tmp_path, monkeypatch):
    from praisonai.scheduler.yaml_loader import create_agent_from_config, load_agent_yaml_with_schedule

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.yaml").write_text("agents:\n  - {name: A, role: R, goal: g, instructions: i}\ntask: go\n" + RULE)
    config, _ = load_agent_yaml_with_schedule(str(tmp_path / "s.yaml"))
    assert _all_deny([create_agent_from_config(config)])


def test_scheduled_yaml_permissions_must_be_a_mapping(tmp_path, monkeypatch):
    from praisonai.scheduler.yaml_loader import create_agent_from_config, load_agent_yaml_with_schedule

    monkeypatch.chdir(tmp_path)
    (tmp_path / "s.yaml").write_text("agents:\n  - {name: A, role: R, goal: g, instructions: i}\ntask: go\npermissions: []\n")
    config, _ = load_agent_yaml_with_schedule(str(tmp_path / "s.yaml"))
    with pytest.raises(ValueError, match="must map patterns"):
        create_agent_from_config(config)


PLACES = {
    "inline": ("approval: {%s, permissions: %s}", ""),
    "agent": ("approval: {%s}\n    permissions: %s", ""),
    "file": ("approval: {%s}", "permissions: %s\n"),
}


def _agents_file(place, settings, rules):
    block, top = PLACES[place]
    block = block % ((settings, rules) if not top else settings)
    return AGENTS.replace("    role: A\n", f"    role: A\n    {block}\n") + (top and top % rules)


def _writes(agent):
    from praisonaiagents.tools import write_file

    agent.tools = [write_file]
    agent.execute_tool("write_file", {"filepath": "new", "content": "x"})
    return os.path.exists("new") and not os.remove("new")


@pytest.mark.parametrize("flags", [[], ["--allow", "write:*"]], ids=["no user rules", "user rules"])
@pytest.mark.parametrize("backend", ["", ", backend: none", ", backend: console", ", backend: auto"])
@pytest.mark.parametrize("mode", ["plan", "dont_ask"])
@pytest.mark.parametrize("place", PLACES)
def test_a_strict_permission_mode_holds_next_to_permissions(built, tmp_path, monkeypatch, place, mode, backend, flags):
    (tmp_path / "work/agents.yaml").write_text(_agents_file(place, f"permission_mode: {mode}{backend}", "{'*': allow}"))
    result = _invoke(monkeypatch, ["run", *flags, "agents.yaml"])
    assert result.exit_code == 0, result.output
    assert not _writes(built[0])


@pytest.mark.parametrize("mode", ["plan", "dont_ask"])
def test_a_workflow_process_starts_with_a_strict_permission_mode(built, tmp_path, monkeypatch, mode):
    (tmp_path / "work/agents.yaml").write_text(f"process: workflow\n{WORKFLOW}".replace(
        "instructions: i", f"instructions: i, approval: {{permission_mode: {mode}}}"))
    result = _invoke(monkeypatch, ["run", "--allow", "write:*", "agents.yaml"])
    assert result.exit_code == 0 and built, result.output
    assert not _writes(built[0])


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("mode", ["accept_edits", "bypass"])
def test_a_deny_of_the_file_holds_in_its_own_permission_mode(built, tmp_path, monkeypatch, place, mode):
    for rules, writes in (("{'bash:rm *': deny}", True), ("{'write:*': deny}", False)):
        built.clear()
        (tmp_path / "work/agents.yaml").write_text(
            _agents_file(place, f"permission_mode: {mode}, backend: none", rules))
        result = _invoke(monkeypatch, ["run", "agents.yaml"])
        assert result.exit_code == 0, result.output
        assert _writes(built[0]) is writes


def test_an_approval_option_replaces_the_permission_mode_of_a_file(built, tmp_path, monkeypatch):
    (tmp_path / "work/agents.yaml").write_text(_agents_file("agent", "permission_mode: plan", "{'*': allow}"))
    result = _invoke(monkeypatch, ["run", "--approval", "auto", "agents.yaml"])
    assert result.exit_code == 0, result.output
    assert _writes(built[0])


@pytest.mark.parametrize("argv", [["run", "agents.yaml"], ["workflow", "run", "w.yaml"]], ids=" ".join)
@pytest.mark.parametrize("flags", [[], ["--allow", "bash:ls*", "--deny", "bash:*"]], ids=["config", "flags"])
def test_the_order_of_the_users_rules_holds_next_to_a_file(built, tmp_path, monkeypatch, argv, flags):
    if not flags:
        (tmp_path / "home/.praisonai/config.yaml").write_text("permissions: {'bash:ls*': allow, 'bash:*': deny}\n")
    for name, text in (("agents", AGENTS), ("w", WORKFLOW)):
        (tmp_path / f"work/{name}.yaml").write_text(text + "permissions: {'bash:*': allow}\n")
    result = _invoke(monkeypatch, [*argv[:-1], *flags, argv[-1]])
    assert result.exit_code == 0, result.output
    from praisonaiagents.tools import execute_command

    built[0].tools = [execute_command]
    ran = [str(built[0].execute_tool("execute_command", {"command": c})) for c in ("ls", "echo a")]
    assert ["'exit_code': 0" in r for r in ran] == [True, False], ran


@pytest.mark.parametrize("flags, config", [(["--allow", "*"], ""), ([], "permissions: {'*': allow}\n")], ids=["flag", "config"])
def test_a_broad_allow_of_the_user_keeps_the_rules_of_a_named_agent(built, tmp_path, monkeypatch, flags, config):
    (tmp_path / "work/.praisonai/agents/r.md").write_text(NAMED_DENY)
    (tmp_path / "home/.praisonai/config.yaml").write_text(config)
    result = _invoke(monkeypatch, ["run", *flags, "--agent", "r", "go"])
    assert result.exit_code == 0, result.output
    assert _all_deny(built)


def test_a_broad_allow_of_the_user_keeps_the_ask_of_an_agent_in_a_file(built, tmp_path, monkeypatch):
    (tmp_path / "work/agents.yaml").write_text(
        AGENTS.replace("    role: A\n", "    role: A\n    permissions: {'bash:cat *': ask}\n"))
    result = _invoke(monkeypatch, ["run", "--allow", "bash:*", "agents.yaml"])
    assert result.exit_code == 0, result.output
    from praisonaiagents.permissions.rules import PermissionAction

    managers = (built[0]._permission_manager, built[0]._approval_backend.permission_manager)
    assert [m.check("bash:cat a").action for m in managers] == [PermissionAction.ASK] * 2


def test_recipe_agents_permissions_apply(built):
    import yaml

    from praisonai.recipe.core import _execute_praisonai_workflow

    _execute_praisonai_workflow({
        "agents": [{"name": "A", "role": "R", "goal": "g"}],
        "tasks": [{"name": "t", "description": "go", "agent": "A"}],
        **yaml.safe_load(RULE),
    }, {}, None, {})
    assert _all_deny(built)


def test_scheduled_approval_block_with_only_permissions_applies(tmp_path, monkeypatch):
    from praisonai.scheduler.yaml_loader import create_agent_from_config, load_agent_yaml_with_schedule

    monkeypatch.chdir(tmp_path)
    agent = "agents:\n  - {name: A, role: R, goal: g, instructions: i, approval: {%spermissions: {'read:*.txt': deny}}}\ntask: go\n"
    (tmp_path / "s.yaml").write_text(agent % "")
    config, _ = load_agent_yaml_with_schedule(str(tmp_path / "s.yaml"))
    assert _all_deny([create_agent_from_config(config)])
    (tmp_path / "s.yaml").write_text(agent % "backend: console, ")
    config, _ = load_agent_yaml_with_schedule(str(tmp_path / "s.yaml"))
    with pytest.raises(ValueError, match="`permissions:` on the agent"):
        create_agent_from_config(config)


def _run_recipe(tmp_path, text):
    from praisonai import recipe

    folder = tmp_path / "work/r"
    folder.mkdir()
    (folder / "TEMPLATE.yaml").write_text("name: r\nversion: 1.0.0\ndescription: d\nworkflow: workflow.yaml\n")
    (folder / "workflow.yaml").write_text(text)
    return recipe.run(str(folder), input="go")


@pytest.mark.parametrize("rule", [RULE, 'approval: {permissions: {"read:*.txt": deny}}\n'], ids=["file", "approval"])
def test_single_agent_recipe_permissions_apply(built, tmp_path, rule):
    result = _run_recipe(tmp_path, "name: Solo\nrole: R\ngoal: g\n" + rule)
    assert _all_deny(built), result.error


class _Reviewer:
    """Channel approval backend that approves and keeps what it was asked."""

    def __init__(self):
        self.asked = []

    def request_approval_sync(self, request, timeout=None):
        from praisonaiagents.approval.protocols import ApprovalDecision

        self.asked.append(request.tool_name)
        return ApprovalDecision(approved=True)


BLOCK = 'approval: {backend: %s, permissions: {"read:*.txt": ask}}'
FLOW = WORKFLOW.replace("instructions: i}", "instructions: i, " + BLOCK + "}")
APPROVAL_FILES = {  # the same block in each kind of file that ``_run_block`` runs
    "agents": AGENTS.replace("    role: A", "    " + BLOCK + "\n    role: A"),
    "workflow": FLOW,
    "flow": "process: workflow\n" + FLOW,
    "include": "name: outer\nsteps:\n  - include: ./r\n",
    "steps recipe": FLOW,
    "team recipe": "agents:\n  - {name: A, role: R, goal: g, " + BLOCK + "}\n"
                   "tasks:\n  - {name: t, description: go, agent: A}\n",
    "single recipe": "name: Solo\nrole: R\ngoal: g\n" + BLOCK + "\n",
}
LATER_FILES = [kind for kind in APPROVAL_FILES if kind != "agents"]


def _run_block(built, tmp_path, monkeypatch, kind, backend):
    """Run the file with ``backend`` named in it and return the agent it built."""
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    text = APPROVAL_FILES[kind]
    text = text % backend if "%s" in text else text
    if "recipe" in kind:
        output = _run_recipe(tmp_path, text).error
    else:
        (tmp_path / "work/r").mkdir()
        (tmp_path / "work/r/agents.yaml").write_text(FLOW % backend)
        (tmp_path / "work/f.yaml").write_text(text)
        output = _invoke(monkeypatch, [*(["run"] if kind in ("agents", "flow") else ["workflow", "run"]), "f.yaml"]).output
    assert len(built) == 1, output
    return built[0]


def _allows(agent, tool, **arguments):
    """Whether the rules and the approval step let the call through."""
    return isinstance(agent._check_tool_approval_sync(tool, arguments), tuple)  # else an error


@pytest.mark.parametrize("kind", APPROVAL_FILES)
def test_the_backend_a_file_names_answers_its_ask_rules(built, tmp_path, monkeypatch, kind):
    reviewer = _Reviewer()
    monkeypatch.setattr("praisonai_bot.cli.approval_backends.resolve_channel_approval_backend", lambda name: reviewer)
    agent = _run_block(built, tmp_path, monkeypatch, kind, "webhook")
    assert _allows(agent, "read_file", filepath="notes.txt")
    assert reviewer.asked == ["read_file"]


@pytest.mark.parametrize("kind", APPROVAL_FILES)
def test_the_console_a_file_names_reads_its_rules(built, tmp_path, monkeypatch, kind):
    agent = _run_block(built, tmp_path, monkeypatch, kind, "console")
    rules = agent._approval_backend.permission_manager.get_rules(agent.name)
    assert ("read:*.txt", "ask") in [(r.pattern, r.action.value) for r in rules]


@pytest.mark.parametrize("kind", APPROVAL_FILES)
def test_backend_auto_in_a_file_settles_its_ask_rules(built, tmp_path, monkeypatch, kind):
    agent = _run_block(built, tmp_path, monkeypatch, kind, "auto")
    assert _allows(agent, "read_file", filepath="notes.txt")


@pytest.mark.parametrize("kind", LATER_FILES)
@pytest.mark.parametrize("backend", ["auto", "bypass", "accept-edits"])
def test_a_file_does_not_approve_tools_that_need_an_approval(built, tmp_path, monkeypatch, kind, backend):
    monkeypatch.setattr("builtins.input", lambda *a: "")
    agent = _run_block(built, tmp_path, monkeypatch, kind, backend)
    assert not _allows(agent, "write_file", file_path="a.md", content="x")
    assert not _allows(agent, "execute_command", command="ls")


@pytest.mark.parametrize("kind", LATER_FILES)
@pytest.mark.parametrize("action", ["ask", "deny"])
@pytest.mark.parametrize("pattern", ["read:*.txt", "read:*"])
def test_backend_auto_in_a_file_keeps_the_users_rules(built, tmp_path, monkeypatch, kind, action, pattern):
    from praisonaiagents.permissions.manager import set_user_permissions

    (tmp_path / "home/.praisonai/config.yaml").write_text(f'permissions:\n  "{pattern}": {action}\n')
    if "recipe" in kind:
        set_user_permissions({pattern: action})
    agent = _run_block(built, tmp_path, monkeypatch, kind, "auto")
    set_user_permissions({pattern: action})  # the command that ended took its rules with it
    assert not _allows(agent, "read_file", filepath="notes.txt")


OUTER = "process: workflow\nname: o\nroles:\n  z: {role: Z, goal: g, backstory: b}\nsteps:\n  - include: ./r\n"
PLAIN = {"agents": AGENTS, "flow": "process: workflow\n" + WORKFLOW, "include": OUTER}


@pytest.fixture
def run_with_approval(built, tmp_path, monkeypatch):
    """Run a kind of file with ``--approval`` and return the agent it built."""
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    monkeypatch.setattr("builtins.input", lambda *a: "")
    (tmp_path / "work/r").mkdir()

    def run(kind, approval, rules="", child=WORKFLOW):
        (tmp_path / "work/r/agents.yaml").write_text(child + rules)
        (tmp_path / "work/f.yaml").write_text(PLAIN[kind] + (rules if kind != "include" else ""))
        result = _invoke(monkeypatch, ["run", "--approval", approval, "f.yaml"])
        assert len(built) == 1, result.output
        return built[0]

    return run


@pytest.mark.parametrize("argv", [
    ["run", "--approval", "none", "go"],
    ["run", "--output", "json", "--approval", "none", "go"],
    ["run", "--approval", "none", "--agent", "r", "go"],
    ["run", "--approval", "none", "agents.yaml"],
], ids=" ".join)
def test_approval_none_runs_what_a_rule_allows(built, files, monkeypatch, argv):
    from praisonaiagents.permissions.manager import set_user_permissions

    rules = {"bash:echo *": "allow"}
    monkeypatch.setattr("builtins.input", lambda *a: "")
    (files / "home/.praisonai/config.yaml").write_text('permissions:\n  "bash:echo *": allow\n')
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    set_user_permissions(rules)
    assert _allows(built[0], "execute_command", command="echo hi")
    assert not _allows(built[0], "execute_command", command="ls")
    assert not _allows(built[0], "write_file", filepath="o.txt", content="x")


@pytest.mark.parametrize("kind", PLAIN)
@pytest.mark.parametrize("source", ["user", "file"])
@pytest.mark.parametrize("approval", ["auto", "bypass"])
def test_the_users_approval_answers_ask_rules(run_with_approval, tmp_path, kind, source, approval):
    if source == "user":
        (tmp_path / "home/.praisonai/config.yaml").write_text(ASK)
    agent = run_with_approval(kind, approval, ASK if source == "file" else "")
    assert _allows(agent, "read_file", filepath="notes.txt")


@pytest.mark.parametrize("kind", PLAIN)
@pytest.mark.parametrize("approval", ["auto", "bypass"])
def test_the_users_approval_keeps_the_denials_of_a_file(run_with_approval, kind, approval):
    agent = run_with_approval(kind, approval, RULE)
    assert not _allows(agent, "read_file", filepath="notes.txt")


def test_the_users_approval_goes_before_the_one_of_an_included_file(run_with_approval):
    assert _allows(run_with_approval("include", "auto", child=FLOW % "plan"), "read_file", filepath="notes.txt")


def test_an_included_file_keeps_its_backend_when_the_user_names_none(built, tmp_path, monkeypatch):
    reviewer = _Reviewer()
    monkeypatch.setattr("praisonai_bot.cli.approval_backends.resolve_channel_approval_backend", lambda name: reviewer)
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    (tmp_path / "work/r").mkdir()
    (tmp_path / "work/r/agents.yaml").write_text(FLOW % "webhook")
    (tmp_path / "work/f.yaml").write_text(OUTER)
    result = _invoke(monkeypatch, ["run", "f.yaml"])
    assert len(built) == 1, result.output
    assert _allows(built[0], "read_file", filepath="notes.txt") and reviewer.asked == ["read_file"]


def test_a_channel_clone_keeps_the_backend_a_file_names(built, tmp_path, monkeypatch):
    reviewer = _Reviewer()
    monkeypatch.setattr("praisonai_bot.cli.approval_backends.resolve_channel_approval_backend", lambda name: reviewer)
    agent = _run_block(built, tmp_path, monkeypatch, "workflow", "webhook")
    clone = agent.clone_for_channel()
    assert _allows(clone, "read_file", filepath="notes.txt") and reviewer.asked == ["read_file"]
    assert clone._perm_deny == agent._perm_deny


@pytest.mark.parametrize("argv", [
    ["run", "go"], ["run", "--profile", "go"], ["run", "agents.yaml"], ["run", "--agent", "r", "go"],
    ["run", *DENY, "go"], ["workflow", "run", "w.yaml"],
    ["run", "--approval", "bypass", "agents.yaml"], ["run", "--approval", "auto", "f.yaml"],
], ids=" ".join)
def test_routes_run_on_a_core_without_process_rules(built, tmp_path, monkeypatch, argv):
    (tmp_path / "work/agents.yaml").write_text(AGENTS)
    (tmp_path / "work/w.yaml").write_text(WORKFLOW)
    (tmp_path / "work/f.yaml").write_text("process: workflow\n" + WORKFLOW)
    (tmp_path / "work/.praisonai/agents/r.md").write_text(NAMED)
    from praisonaiagents.permissions import manager, user_rules

    # The core's own modules use these helpers; only outside imports lose them.
    class _OlderCore(type(manager)):
        def __getattribute__(self, name):
            if name in {"set_user_permissions", "get_user_permissions", "attach_file_permissions"} and not (
                sys._getframe(1).f_globals["__name__"].startswith("praisonaiagents.")
            ):
                raise AttributeError(name)
            return super().__getattribute__(name)

    monkeypatch.setattr(manager, "__class__", _OlderCore)
    monkeypatch.setattr(user_rules, "__class__", _OlderCore)
    result = _invoke(monkeypatch, argv)
    assert built and result.exit_code == 0, result.output


def test_prompt_approval_runs_with_an_older_praisonai_code(built, monkeypatch):
    monkeypatch.delattr("praisonai_code.cli.features._approval_bridge.resolve_run_approval")
    _invoke(monkeypatch, ["run", "--approval", "auto", "go"])
    assert type(built[0]._approval_backend).__name__ == "AutoApproveBackend"


@pytest.mark.parametrize("flags", [[], ["--approval", "auto"], ["--allow", "read:*"]], ids=" ".join)
@pytest.mark.parametrize("extra", ["", "    permissions: {x: deny}\n"])
def test_agent_permissions_must_be_a_mapping(built, tmp_path, monkeypatch, flags, extra):
    (tmp_path / "work/agents.yaml").write_text(
        AGENTS.replace("    role: A\n", "    role: A\n    approval: {permissions: ['bash:*']}\n" + extra))
    result = _invoke(monkeypatch, ["run", *flags, "agents.yaml"])
    assert result.exit_code != 0 and not built
    assert "approval.permissions' must map patterns to allow, deny or ask, got list" in " ".join(
        f"{result.output} {result.exception}".replace("│", " ").split())


@pytest.mark.parametrize("rules, denied", [
    ({"read:notes.txt": "deny", "read:*": "allow"}, True),
    ({"read:notes.txt": "allow", "read:*": "deny"}, False),
    ({"read:*": "allow", "*": "deny"}, False),
])
@pytest.mark.parametrize("argv", [["run", "w.yaml"], ["workflow", "run", "w.yaml"]], ids=" ".join)
def test_the_rules_of_a_workflow_file_keep_their_order(built, tmp_path, monkeypatch, argv, rules, denied):
    block = "permissions:\n" + "".join(f'  "{p}": {a}\n' for p, a in rules.items())
    head = "process: workflow\n" if argv[0] == "run" else ""
    (tmp_path / "work/w.yaml").write_text(head + WORKFLOW + block)
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    assert _all_deny(built) is denied


@pytest.mark.parametrize("parent, own, denied", [
    ('"read:*.txt": deny', "", True),
    ('"read:*.txt": deny', '"read:*": allow', True),
    ('"read:*": deny', '"read:notes.txt": allow', False),
    ('"read:*": allow', '"read:*.txt": deny', True),
    ('"read:*.txt": allow', '"read:*.txt": deny', True),
])
def test_the_rules_of_a_file_reach_the_files_it_includes(built, tmp_path, monkeypatch, parent, own, denied):
    (tmp_path / "work/inc").mkdir()
    (tmp_path / "work/inc/agents.yaml").write_text(WORKFLOW + (f"permissions: {{{own}}}\n" if own else ""))
    (tmp_path / "work/w.yaml").write_text(f"name: p\npermissions: {{{parent}}}\nsteps:\n  - include: ./inc\n")
    result = _invoke(monkeypatch, ["workflow", "run", "w.yaml"])
    assert built, result.output
    assert _all_deny(built) is denied


def test_the_rules_of_a_template_apply(built, tmp_path):
    from praisonai.cli.features.templates import TemplatesHandler

    folder = tmp_path / "work/tpl"
    folder.mkdir()
    (folder / "TEMPLATE.yaml").write_text("name: tpl\nversion: 1.0.0\nworkflow: workflow.yaml\n")
    (folder / "workflow.yaml").write_text(
        "agents:\n  - {name: A, role: R, goal: g, backstory: b}\n"
        "tasks:\n  - {name: t, description: go, expected_output: x, agent: A}\n" + RULE)
    TemplatesHandler().cmd_run(["./tpl"])
    assert _all_deny(built)


def test_the_approval_of_a_template_agent_applies(built, tmp_path):
    from praisonai.cli.features.templates import TemplatesHandler

    folder = tmp_path / "work/tpl"
    folder.mkdir()
    (folder / "TEMPLATE.yaml").write_text("name: tpl\nversion: 1.0.0\nworkflow: workflow.yaml\n")
    (folder / "workflow.yaml").write_text(
        "agents:\n  - {name: A, role: R, goal: g, backstory: b, approval: {permissions: {'read:*.txt': deny}}}\n"
        "tasks:\n  - {name: t, description: go, expected_output: x, agent: A}\n")
    TemplatesHandler().cmd_run(["./tpl"])
    assert _all_deny(built)


@pytest.mark.parametrize("server", ["serve", "jobs", "recipe"])
def test_a_server_process_that_reloads_applies_the_rules(built, files, monkeypatch, server):
    from praisonaiagents.permissions.manager import get_user_permissions
    from praisonaiagents.permissions.user_rules import user_rules_approve

    (files / "home/.praisonai/config.yaml").write_text(RULE)
    if server == "jobs":
        from praisonai.jobs import server as jobs

        monkeypatch.setattr(jobs, "create_app", lambda: "app")
        assert jobs._create_server_app() == "app"
        assert get_user_permissions() == {}  # a host that starts it in its own process
        monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
        monkeypatch.setenv("PRAISONAI_JOBS_IN_WORKERS", "")
        jobs.start_server(reload=True)
        assert jobs._create_server_app() == "app"
    elif server == "recipe":
        from praisonai.recipe import serve as recipes

        monkeypatch.setattr(recipes, "create_app", lambda config: "app")
        assert recipes._app_factory() == "app"
    else:
        from praisonai.cli.features import serve

        monkeypatch.setenv(serve._SERVE_RELOAD_ENV, '{"builder": "_app", "config": {}}')
        monkeypatch.setattr(serve.ServeHandler, "_app", lambda self, config: lambda *a: None, raising=False)
        assert serve._serve_app_factory()
    assert get_user_permissions() == {"read:*.txt": "deny"}
    assert not user_rules_approve()  # others call the agents of this process


@pytest.mark.parametrize("argv, approves", [
    (["serve", "agents", "--file", "agents.yaml"], False),
    (["serve", "a2a", "--file", "agents.yaml"], False),
    (["serve", "unified", "--file", "agents.yaml"], False),
    (["serve", "jobs"], False),
    (["recipe", "serve"], False),
    (["mcp", "serve", "--transport", "http-stream"], False),
    (["mcp", "serve"], False),
    (["app", "--config", "agents.yaml"], False),
    (["serve", "acp"], True),
    (["run", "agents.yaml"], True),
    (["workflow", "run", "w.yaml"], True),
], ids=str)
def test_an_allow_rule_approves_on_the_command_line_and_not_in_a_server(built, files, monkeypatch, argv, approves):
    from praisonaiagents.permissions.user_rules import user_rules_approve

    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: seen.append(user_rules_approve()))
    seen = []
    result = _invoke(monkeypatch, argv)
    assert seen in ([], [approves]) and user_rules_approve() is approves, result.output


def test_the_call_server_and_the_dashboard_are_for_others(monkeypatch):
    from praisonai.api import call
    from praisonai.cli.commands import dashboard
    from praisonaiagents.permissions import user_rules

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_CALL_BIND_HOST", "")  # the server sets it for good
    monkeypatch.setattr(call, "build_call_app", lambda **kwargs: None)
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    call.run_server(8090)
    assert not user_rules.user_rules_approve()
    user_rules.let_user_rules_approve(True)
    dashboard._guard(None, "127.0.0.1")
    assert not user_rules.user_rules_approve()


def test_an_agent_behind_a_server_keeps_the_default_approval(built, files, monkeypatch):
    """The user's allow answers on their command line only; their deny holds in both."""
    (files / "home/.praisonai/config.yaml").write_text(
        "permissions:\n  'write:*': allow\n  'read:*.txt': deny\n")
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    call = ("write_file", {"filepath": "o.txt", "content": "x"})
    seen = []

    def serve(app, **kwargs):
        from fastapi.testclient import TestClient

        TestClient(app, base_url="http://127.0.0.1").post("/agents", json={"query": "go"})
        seen.append(built[-1]._resolve_approval_decision(*call, is_async=False).approved)

    monkeypatch.setattr("uvicorn.run", serve)
    result = _invoke(monkeypatch, ["serve", "agents", "--file", "agents.yaml"])
    assert seen == [False] and _all_deny(built), result.output


@pytest.mark.parametrize("flags, answered", [([], False), (["--approval", "auto"], True)])
def test_the_chosen_backend_answers_for_steps_without_an_agent(built, tmp_path, monkeypatch, flags, answered):
    (tmp_path / "work/w.yaml").write_text(
        "name: w\nprocess: workflow\nagents:\n  a: {name: A, role: A, goal: g, instructions: i}\n"
        "steps:\n  - {name: s, action: go}\npermissions: {'write:*': ask}\n")
    result = _invoke(monkeypatch, ["run", *flags, "w.yaml"])
    assert built, result.output
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    call = ("write_file", {"filepath": "o.txt", "content": "x"})
    assert built[-1]._resolve_approval_decision(*call, is_async=False).approved is answered


def test_a_disabled_approval_block_of_a_file_changes_no_rule():
    from praisonai._approval_spec import apply_file_approval
    from praisonaiagents import Agent
    from praisonaiagents.permissions.manager import attach_file_permissions

    agent = Agent(name="a", instructions="i")
    attach_file_permissions(agent, {}, {"permissions": {"write:*": "ask"}})
    apply_file_approval(agent, {"backend": "auto", "enabled": False})
    assert agent._file_permissions == {"write:*": "ask"}


def _load_script(monkeypatch, name):
    """Load ``src/praisonai/<name>.py``, which is not in the package, without a web framework."""
    from pathlib import Path
    from unittest.mock import MagicMock

    for module in ("flask", "flask_cors", "markdown"):
        monkeypatch.setitem(sys.modules, module, MagicMock())
    spec = importlib.util.spec_from_file_location(f"_{name}_script", Path(__file__).parents[2] / f"{name}.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.parametrize("server", ["api", "api_server", "app", "--serve"])
def test_a_server_is_marked_before_it_builds_an_agent(built, tmp_path, monkeypatch, server):
    """A denial of the file then stays above an allow of the user."""
    from praisonai import PraisonAI
    from praisonaiagents import Agent, AgentTeam
    from praisonaiagents.permissions.user_rules import user_rules_approve

    seen, init = [], Agent.__init__
    monkeypatch.setattr(Agent, "__init__", lambda self, *a, **k: seen.append(user_rules_approve()) or init(self, *a, **k))
    monkeypatch.setattr("uvicorn.run", lambda *args, **kwargs: None)
    monkeypatch.setattr(AgentTeam, "launch", lambda self, **kwargs: sys.exit())
    text = {"app": "agents:\n  - {name: A, instructions: i}\n", "--serve": WORKFLOW}.get(server, AGENTS)
    (tmp_path / "work/agents.yaml").write_text(text)
    monkeypatch.setattr(sys, "argv", ["praisonai", "agents.yaml", "--serve"] if server == "--serve" else ["server"])
    if server == "app":
        _invoke(monkeypatch, ["app", "--config", "agents.yaml"])
    elif server == "--serve":
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)  # else the legacy parser ignores argv
        with contextlib.suppress(SystemExit):
            PraisonAI().main()
    else:
        script = _load_script(monkeypatch, server)
        script.basic() if server == "api" else PraisonAI(agent_file="agents.yaml").run()
    assert seen and not any(seen)


@pytest.mark.parametrize("place", ["top", "agent", "inline"])
def test_a_narrower_denial_holds_behind_an_allow_of_the_same_block(built, tmp_path, monkeypatch, place):
    rules = '{"bash:*": allow, "bash:rm *": deny}'
    block = {"top": "", "agent": f"permissions: {rules}", "inline": f"approval: {{permissions: {rules}}}"}[place]
    agent = _run_agent_block(built, tmp_path, monkeypatch, block, top=f"permissions: {rules}\n" if place == "top" else "")
    assert _allows(agent, "execute_command", command="echo hi")
    assert not _allows(agent, "execute_command", command="rm x")


@pytest.mark.parametrize("rule, wider, tool, refused, runs", [
    ("execute_command:echo *", "bash:*", "execute_command", {"command": "echo hi"}, {"command": "ls"}),
    ("write_file:a.txt", "write:*", "write_file", {"filepath": "a.txt", "content": "x"}, {"filepath": "b.txt", "content": "x"}),
], ids=["command", "file"])
@pytest.mark.parametrize("argv", [
    ["chat", "go"], ["code", "-p", "go"], ["loop", "-n", "1", "go"], ["workflow", "run", "w.yaml"]], ids=" ".join)
def test_a_denial_by_tool_name_and_argument_holds(built, files, monkeypatch, argv, rule, wider, tool, refused, runs):
    (files / "home/.praisonai/config.yaml").write_text(f'permissions:\n  "{rule}": deny\n  "{wider}": allow\n')
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert _allows(built[0], tool, **runs)
    assert built[0]._check_permission_manager_deny(tool, refused) or not _allows(built[0], tool, **refused)


@pytest.mark.parametrize("rules", ['"*": ask', '"edit:*": ask', "default: ask"])
@pytest.mark.parametrize("command", [["run"], ["run", "--approval", "none"], ["chat"], ["code", "-p"]], ids=" ".join)
def test_an_ask_rule_counts_for_an_edit_in_every_command(built, files, monkeypatch, command, rules):
    config = files / "home" / ".praisonai" / "config.yaml"
    config.write_text(f"permissions:\n  {rules}\n")
    note = files / "work" / "a.txt"
    note.write_text("hello")
    result = _invoke(monkeypatch, [*command, "go"])
    assert built, result.output
    for agent in built:
        agent.execute_tool("edit_file", {"filepath": "a.txt", "old_string": "hello", "new_string": "bye"})
    assert note.read_text() == "hello"


@pytest.mark.parametrize("rules, changed", [
    ('"edit:a.txt": allow\n  "*": ask', True), ('"edit:b.txt": allow\n  "*": ask', False),
    ('"edit:a.txt": ask\n  "*": allow', False), ('"apply_patch": ask\n  "edit:*": allow', False)])
def test_a_rule_on_the_file_of_a_patch_comes_before_a_catch_all(built, files, monkeypatch, rules, changed):
    (files / "home/.praisonai/config.yaml").write_text(f"permissions:\n  {rules}\n")
    note = files / "work/a.txt"
    note.write_text("hello\n")
    _invoke(monkeypatch, ["run", "go"])
    patch = "*** Begin Patch\n*** Update File: a.txt\n@@\nhello\n===\nbye\n*** End Patch"
    out = built[0].execute_tool("apply_patch", {"patch": patch})
    assert (note.read_text() == "bye\n") is changed, out


def test_an_edit_in_run_still_needs_no_answer_without_a_rule(built, files, monkeypatch):
    note = files / "work" / "a.txt"
    note.write_text("hello")
    _invoke(monkeypatch, ["run", "go"])
    built[0].execute_tool("edit_file", {"filepath": "a.txt", "old_string": "hello", "new_string": "bye"})
    assert note.read_text() == "bye"


CHANGES = {
    "write_file": {"filepath": "b.txt", "content": "x"},
    "edit_file": {"filepath": "a.txt", "old_string": "a", "new_string": "b"},
    "execute_command": {"command": "touch c.txt"},
}
PLAN_ROUTES = [
    ["run", "--plan", "go"], ["run", "--approval", "plan", "go"], ["run", "--plan", "--profile", "go"],
    ["run", "--plan", "--output", "json", "go"], ["run", "--plan", "--agent", "r", "go"],
    ["run", "--approval", "plan", "agents.yaml"], ["run", "--approval", "plan", "--profile", "agents.yaml"],
    ["run", "--approval", "plan", "f.yaml"], ["workflow", "run", "w.yaml", "--approval", "plan"],
    ["run", "--approval", "plan", "--allow", "write:*", "agents.yaml"],
    ["run", "--approval", "plan", "--allow", "write:*", "f.yaml"],
    ["code", "--plan", "-p", "go"], ["chat", "--approval", "plan", "go"],
    ["run", "own_agents.yaml"], ["run", "own_flow.yaml"], ["workflow", "run", "own_flow.yaml"],
    ["run", "--deny", "x", "own_agents.yaml"], ["run", "--deny", "x", "own_flow.yaml"],
]


@pytest.mark.parametrize("variable", [None, "true"])
@pytest.mark.parametrize("argv", PLAN_ROUTES, ids=" ".join)
def test_plan_mode_changes_nothing_on_any_route(built, files, monkeypatch, argv, variable):
    work = files / "work"
    (work / "f.yaml").write_text("process: workflow\n" + WORKFLOW)
    (work / "own_flow.yaml").write_text("process: workflow\n" + WORKFLOW.replace("a: {", "a: {approval: {backend: plan}, "))
    (work / "own_agents.yaml").write_text(AGENTS.replace("role: A", "role: A\n    approval: {backend: plan}"))
    if variable:
        monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", variable)
    else:
        monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    result = _invoke(monkeypatch, argv)
    assert built, result.output
    for agent in built:
        for tool, arguments in CHANGES.items():
            assert not _allows(agent, tool, **arguments), tool
        assert _allows(agent, "read_file", filepath="a.txt")


@pytest.mark.parametrize("argv, options", [
    (["run", "f.yaml"], []), (["run", "f.yaml"], ["--approval", "auto"]),
    (["workflow", "run", "w.yaml"], []), (["workflow", "run", "w.yaml"], ["--approval", "auto"]),
    (["workflow", "run", "w.yaml"], ["--trust"]),
    (["workflow", "run", "w.yaml"], ["--approval", "auto", "--approve-all-tools"]),
], ids=" ".join)
def test_the_approval_options_count_in_a_workflow_without_rules(built, files, monkeypatch, argv, options):
    (files / "work/f.yaml").write_text("process: workflow\n" + WORKFLOW)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    result = _invoke(monkeypatch, [*argv, *options])
    assert built, result.output
    monkeypatch.setattr("sys.stdin", io.StringIO())
    assert _allows(built[0], "write_file", **CHANGES["write_file"]) is bool(options)


def test_a_workflow_may_hold_an_agent_without_a_permission_mode():
    from types import SimpleNamespace

    from praisonaiagents import AudioAgent

    from praisonai._approval_spec import apply_workflow_approvals

    for approval in (None, {"backend": "auto"}, {"backend": "plan"}):
        apply_workflow_approvals(SimpleNamespace(_file_approvals=[(AudioAgent(), approval)]))
        apply_workflow_approvals(SimpleNamespace(_file_approvals=[(AudioAgent(), None)]), approval)
