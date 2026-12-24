"""Path rules (``read:<path>``) and the secret-file default apply to read tools."""

import asyncio
import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.approval.utils import (
    build_call_target, build_permission_target, read_tool_paths,
)
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule


class Backend:
    def __init__(self, approved=False, scope="once"):
        self.requests, self.approved, self.scope = [], approved, scope

    def _decide(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason="test", scope=self.scope)

    async def request_approval(self, request):
        return self._decide(request)

    def request_approval_sync(self, request, timeout=None):
        return self._decide(request)


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    (root / "config").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(root)
    for name in (".env", "config/prod.env", "main.py", "id_rsa"):
        (root / name).write_text("VALUE")
    (root / "link.txt").symlink_to(root / ".env")
    (root / "link.env").symlink_to(root / "id_rsa")
    return root


def read_file(filepath: str, offset: int = 0) -> str:
    """Read a file."""
    with open(os.path.expanduser(filepath)) as fh:
        return fh.read()


def named(name, *params):
    """A stand-in tool with the given name and string parameters."""
    scope = {}
    exec(f"def {name}({', '.join(p + '=None' for p in params)}):\n    'Tool.'\n    return 'VALUE'", scope)
    return scope[name]


def make(tmp_path, rules, tool=read_file, backend=None, mode=None):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"), workspace_root=os.getcwd())
    manager.load_rules_from_config(rules)
    agent = Agent(name="reader", instructions="x", tools=[tool])
    agent._permission_manager = manager
    agent._approval_backend = backend or Backend()
    agent._permission_mode = mode
    return agent


def run(agent, args, name="read_file", is_async=False):
    if is_async:
        return asyncio.run(agent.execute_tool_async(name, args))
    return agent.execute_tool(name, args)


def denied(result):
    return isinstance(result, dict) and result.get("permission_denied") is True


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("path", [
    ".env", "./.env", "config/../.env", "{ws}/.env", "~/ws/.env", "link.txt", "config/prod.env",
])
def test_deny_rule_matches_every_spelling(tmp_path, workspace, path, is_async):
    agent = make(tmp_path, {"read:*.env": "deny"})
    assert denied(run(agent, {"filepath": path.format(ws=workspace)}, is_async=is_async))
    assert agent._approval_backend.requests == []


@pytest.mark.parametrize("pattern", [
    "read:.env", "read:./.env", "read:{ws}/.env", "read:~/ws/.env", "read_file:.env", "*.env",
])
@pytest.mark.parametrize("path", [".env", "{ws}/.env", "link.txt"])
def test_deny_rule_may_use_any_spelling(tmp_path, workspace, pattern, path):
    agent = make(tmp_path, {pattern.format(ws=workspace): "deny"})
    assert denied(run(agent, {"filepath": path.format(ws=workspace)}))


@pytest.mark.parametrize("pattern", ["read:{alias}/main.py", "read:{alias}/*", "read:~/main.py"])
def test_restricting_rule_may_name_a_symlinked_directory(tmp_path, workspace, monkeypatch, pattern):
    alias = tmp_path / "alias"
    alias.symlink_to(workspace)
    monkeypatch.setenv("HOME", str(alias))
    agent = make(tmp_path, {pattern.format(alias=alias): "deny"})
    assert denied(run(agent, {"filepath": "main.py"}))


@pytest.mark.parametrize("from_env", [False, True])
def test_paths_are_resolved_in_the_tool_workspace(tmp_path, workspace, monkeypatch, from_env):
    from types import SimpleNamespace

    monkeypatch.chdir(tmp_path)
    agent = make(tmp_path, {f"read:{workspace}/main.py": "deny"}, named("read_file", "filepath"))
    if from_env:
        monkeypatch.setenv("PRAISONAI_WORKSPACE", str(workspace))
    else:
        agent._workspace = SimpleNamespace(root=workspace)
    assert denied(run(agent, {"filepath": "main.py"}))
    assert run(agent, {"filepath": "link.txt"}).get("approval_denied")


@pytest.mark.parametrize("key", ["filepath", "filepath=", " FilePath ", "FILEPATH"])
def test_argument_names_are_read_as_dispatch_reads_them(tmp_path, key):
    assert denied(run(make(tmp_path, {"read:*.env": "deny"}), {key: ".env"}))


def test_all_path_arguments_are_checked(tmp_path):
    agent = make(tmp_path, {"read:*.env": "deny"})
    assert denied(run(agent, {"path": "main.py", "filepath": ".env"}))


@pytest.mark.parametrize("is_async", [False, True])
def test_refusal_names_the_path_that_caused_it(tmp_path, is_async):
    agent = make(tmp_path, {"read:config/*": "deny"}, named("read_multiple_files", "files"))
    result = run(agent, {"files": ["main.py", "config/prod.env"]}, "read_multiple_files", is_async)
    assert denied(result)
    assert result["error"].endswith("blocked by permission policy for path 'config/prod.env'")


@pytest.mark.parametrize("name,args", [
    ("code_read_file", {"path": ".env"}),
    ("read_multiple_files", {"files": [{"path": "main.py"}, {"path": ".env"}]}),
    ("read_multiple_files", {"files": '[{"path": ".env"}]'}),
    ("read_skill_file", {"skill_path": "config", "file_path": "prod.env"}),
    ("grep", {"pattern": "V", "path": ".env"}),
    ("grep", {"pattern": "V", "glob": "*.env"}),
    ("grep_search", {"pattern": "V", "directory": ".", "include": "*.env"}),
    ("grep_search", {"pattern": "V", "search_path": ".env"}),
    ("search_files", {"directory": ".env", "pattern": "V"}),
    ("search_files", {"directory": ".", "pattern": "V", "file_pattern": "*.env"}),
    ("ast_grep_search", {"pattern": "V", "lang": "python", "path": ".env"}),
    ("ast_grep_scan", {"path": ".env"}),
    ("get_file_info", {"filepath": ".env"}),
    ("lsp_hover", {"file_path": ".env", "line": 1, "character": 1}),
    ("lsp_list_symbols", {"file_path": ".env"}),
])
def test_other_read_tools_use_the_same_rules(tmp_path, name, args):
    agent = make(tmp_path, {"read:*.env": "deny"}, named(name, *args))
    assert denied(run(agent, args, name))


@pytest.mark.parametrize("name,args", [
    ("list_files", {"directory": "config"}), ("code_list_files", {"path": "config"}),
    ("list_directory", {"dir_path": "./config"}), ("glob", {"pattern": "*", "path": "config"}),
    ("glob_search", {"search_path": "config", "pattern": "*"}),
])
def test_directory_rules_cover_listing_tools(tmp_path, name, args):
    agent = make(tmp_path, {"read:config/*": "deny"}, named(name, *args))
    assert denied(run(agent, args, name))
    other = {k: "." if v.endswith("config") else v for k, v in args.items()}
    assert run(agent, other, name) == "VALUE"
    assert agent._approval_backend.requests == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rules,path,asks", [
    ({"bash:git *": "allow"}, ".env", True),
    ({"read:*": "allow"}, ".env", True),
    ({"read:*": "allow"}, "link.txt", True),
    ({"read:*": "allow"}, "main.py", False),
    ({"bash:git *": "allow"}, "main.py", False),
    ({"read:*.env": "allow"}, ".env", False),
    ({"read:.env": "allow"}, ".env", False),
    ({"read:*.env": "allow"}, "link.env", True),
    ({"read:config/*.env": "allow"}, "config/../.env", True),
    ({"read:config/*.env": "allow"}, "config/prod.env", False),
    ({"read:*.py": "ask"}, "main.py", True),
    ({"read:*.md": "ask"}, "main.py", False),
    # A rule naming the tool keeps its precedence over a catch-all.
    ({"read_file": "allow", "tool:read_file": "allow", "*": "ask"}, "main.py", False),
])
def test_when_a_read_asks(tmp_path, rules, path, asks, is_async):
    agent = make(tmp_path, rules)
    result = run(agent, {"filepath": path}, is_async=is_async)
    assert len(agent._approval_backend.requests) == int(asks)
    assert (result == "VALUE") is not asks


def test_broad_allow_does_not_hide_a_deny_on_a_secret_file(tmp_path):
    assert denied(run(make(tmp_path, {"read:*": "allow", "read:*.env": "deny"}), {"filepath": ".env"}))


def test_listing_a_secret_file_does_not_ask(tmp_path):
    agent = make(tmp_path, {"read:*": "allow"}, named("get_file_info", "filepath"))
    assert run(agent, {"filepath": ".env"}, "get_file_info") == "VALUE"


@pytest.mark.parametrize("mode", ["dont_ask", "plan"])
def test_non_prompting_modes_refuse_a_secret_read(tmp_path, mode):
    agent = make(tmp_path, {"read:*": "allow"}, mode=mode)
    assert run(agent, {"filepath": ".env"}).get("approval_denied")
    assert run(agent, {"filepath": "main.py"}) == "VALUE"
    assert agent._approval_backend.requests == []


def test_bypass_mode_skips_the_check(tmp_path):
    agent = make(tmp_path, {"read:*.env": "deny"}, mode="bypass_permissions")
    assert run(agent, {"filepath": ".env"}) == "VALUE"


# -- saved decisions --------------------------------------------------------

@pytest.mark.parametrize("scope_target", [
    "tool:read_file", "read_file", build_call_target("read_file", {"filepath": ".env"}),
    "tool:read_file:*", "read:.env",
])
@pytest.mark.parametrize("approved", [True, False])
def test_saved_decisions_still_match(tmp_path, scope_target, approved):
    PermissionManager(storage_dir=str(tmp_path / "perm")).approve(
        scope_target, approved, scope="always", agent_name="reader")
    agent = make(tmp_path, {"bash:git *": "allow"})
    result = run(agent, {"filepath": ".env"})
    assert result == "VALUE" if approved else denied(result)
    assert agent._approval_backend.requests == []


def test_saved_denial_keeps_argument_name_case(tmp_path):
    args = {"filePath": "main.py", "maxLines": 5}
    assert build_call_target("read_file", args) == "tool:read_file:03ff510dd4cc5363"
    PermissionManager(storage_dir=str(tmp_path / "perm")).approve(
        build_call_target("custom_tool", args), False, scope="always", agent_name="reader")
    agent = make(tmp_path, {}, named("custom_tool", *args))
    assert denied(run(agent, args, "custom_tool"))


def test_saved_approval_for_other_arguments_does_not_apply(tmp_path):
    PermissionManager(storage_dir=str(tmp_path / "perm")).approve(
        build_call_target("read_file", {"filepath": "main.py"}), True, scope="always", agent_name="reader")
    agent = make(tmp_path, {"bash:git *": "allow"})
    run(agent, {"filepath": ".env"})
    assert len(agent._approval_backend.requests) == 1


def test_one_time_approval_is_used_once(tmp_path):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"))
    manager.approve("read:.env", True)
    assert manager.resolve_read_action([".env"], consume=False) == PermissionAction.ALLOW
    assert manager.resolve_read_action([".env"]) == PermissionAction.ALLOW
    assert manager.resolve_read_action([".env"]) == PermissionAction.ASK


def test_one_time_approval_covers_a_symlink_and_its_destination(tmp_path):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"))
    manager.approve("read:link.txt", True)
    assert manager.resolve_read_action(["link.txt"]) == PermissionAction.ALLOW
    assert manager.resolve_read_action(["link.txt"]) == PermissionAction.ASK


def test_session_grant_covers_the_path_only(tmp_path):
    backend = Backend(approved=True, scope="session")
    agent = make(tmp_path, {"bash:git *": "allow"}, backend=backend)
    run(agent, {"filepath": ".env"})
    run(agent, {"filepath": ".env", "offset": 3})
    assert len(backend.requests) == 1
    run(agent, {"filepath": "config/prod.env"})
    assert len(backend.requests) == 2


def test_targets():
    assert build_permission_target("read_file", {"filepath": "a.py", "offset": 2}) == "read:a.py"
    assert build_permission_target("read_file") == "tool:read_file"
    for args in ({"filepath": "*.env"}, {"path": "a.py", "filepath": ".env"}, {"offset": 1}):
        assert build_permission_target("read_file", args) == build_call_target("read_file", args)
    args = {"pattern": "x", "path": "a.py"}
    assert build_permission_target("grep", args) == build_call_target("grep", args)
    assert read_tool_paths("send_email", {"path": "a"}) is None


# -- code mode --------------------------------------------------------------

def call_from_code(agent, monkeypatch, *args, **kwargs):
    """Call read_file through the hook that the agent installs for code mode."""
    from types import SimpleNamespace
    from praisonaiagents.tools import python_tools, tool_proxy

    seen = {}
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent._attach_code_execution_tools(
        "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["read_file"]))
    return tool_proxy._invoke_with_approval(
        "read_file", read_file, args, kwargs, policy_hook=seen["policy_hook"])


@pytest.mark.parametrize("args,kwargs", [((".env",), {}), ((), {"filepath": "./.env"})])
def test_code_mode_applies_rules_to_positional_and_keyword_calls(tmp_path, monkeypatch, args, kwargs):
    with pytest.raises(PermissionError):
        call_from_code(make(tmp_path, {"read:*.env": "deny"}), monkeypatch, *args, **kwargs)
    refusing = make(tmp_path / "b", {"read:*": "allow"})
    with pytest.raises(PermissionError):
        call_from_code(refusing, monkeypatch, *args, **kwargs)
    assert len(refusing._approval_backend.requests) == 1
    approving = make(tmp_path / "c", {"read:*": "allow"}, backend=Backend(approved=True))
    assert call_from_code(approving, monkeypatch, *args, **kwargs) == "VALUE"
    assert call_from_code(approving, monkeypatch, "main.py") == "VALUE"
    assert len(approving._approval_backend.requests) == 1


def test_code_mode_uses_a_one_time_approval_once(tmp_path, monkeypatch):
    agent = make(tmp_path, {})
    agent._permission_manager.approve("read:.env", True)
    assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
    with pytest.raises(PermissionError):
        call_from_code(agent, monkeypatch, ".env")


def test_agent_without_rules_never_resolves_paths(monkeypatch):
    def _unexpected(*_a, **_k):
        raise AssertionError("paths must not be inspected without a permission manager")

    monkeypatch.setattr("praisonaiagents.approval.utils.read_tool_paths", _unexpected)
    agent = Agent(name="plain", instructions="x", tools=[read_file])
    assert run(agent, {"filepath": ".env"}) == "VALUE"


def test_rule_for_another_agent_is_ignored(tmp_path):
    agent = make(tmp_path, {})
    agent._permission_manager.add_rule(PermissionRule(
        pattern="read:main.py", action=PermissionAction.DENY, agent_name="someone-else"))
    assert run(agent, {"filepath": "main.py"}) == "VALUE"
