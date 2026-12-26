"""Path rules (``read:<path>``) and the secret-file default apply to read tools."""

import asyncio
import os

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.approval.utils import (
    build_call_target, build_permission_target, read_tool_paths,
)
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule


# A broad allow, with which secret files still ask.
READS = {"read:*": "allow"}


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
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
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
    ({"read:*": "allow"}, ".env", True),
    ({"read:**": "allow"}, ".env", True),
    ({"*": "allow"}, ".env", True),
    ({"read:docs/*": "deny"}, ".env", True),
    ({"read_file:*.md": "deny"}, ".env", True),
    # Rules about other tools only leave reads as they are.
    ({"bash:git *": "allow"}, ".env", False),
    ({"write:*": "ask", "tool:send_*": "deny"}, ".env", False),
    ({"tool:read_file": "allow"}, ".env", False),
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
    agent = make(tmp_path, READS)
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
    agent = make(tmp_path, READS)
    run(agent, {"filepath": ".env"})
    assert len(agent._approval_backend.requests) == 1


def test_one_time_approval_is_used_once(tmp_path):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"))
    manager.load_rules_from_config(READS)
    manager.approve("read:.env", True)
    assert manager.resolve_read_action([".env"], consume=False) == PermissionAction.ALLOW
    assert manager.resolve_read_action([".env"]) == PermissionAction.ALLOW
    assert manager.resolve_read_action([".env"]) == PermissionAction.ASK


def test_one_time_approval_covers_a_symlink_and_its_destination(tmp_path):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"))
    manager.load_rules_from_config(READS)
    manager.approve("read:link.txt", True)
    assert manager.resolve_read_action(["link.txt"]) == PermissionAction.ALLOW
    assert manager.resolve_read_action(["link.txt"]) == PermissionAction.ASK


def test_session_grant_covers_the_path_only(tmp_path):
    backend = Backend(approved=True, scope="session")
    agent = make(tmp_path, READS, backend=backend)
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

def call_from_code(agent, monkeypatch, *args, tool=read_file, **kwargs):
    """Call *tool* through the hook that the agent installs for code mode."""
    from types import SimpleNamespace
    from praisonaiagents.tools import python_tools, tool_proxy

    seen = {}
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent._attach_code_execution_tools(
        "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=[tool.__name__]))
    return tool_proxy._invoke_with_approval(
        tool.__name__, tool, args, kwargs, policy_hook=seen["policy_hook"])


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


@pytest.mark.parametrize("pattern", ["{}", "tool:{}"])
@pytest.mark.parametrize("name", ["lookup", "read_file"])
def test_code_mode_asks_for_a_tool_name_rule(tmp_path, monkeypatch, name, pattern):
    tool, rules = named(name, "filepath"), {pattern.format(name): "ask"}
    refusing = make(tmp_path / "a", rules, tool)
    with pytest.raises(PermissionError):
        call_from_code(refusing, monkeypatch, "main.py", tool=tool)
    approving = make(tmp_path / "b", rules, tool, backend=Backend(approved=True))
    for prompts in (1, 2):  # each call of a script asks
        assert call_from_code(approving, monkeypatch, "main.py", tool=tool) == "VALUE"
        assert len(approving._approval_backend.requests) == prompts


def test_code_mode_asks_once_for_a_tool_that_always_needs_approval(tmp_path, monkeypatch):
    tool, backend = named("write_file", "filepath"), Backend(approved=True)
    registry = get_approval_registry()
    registry.set_backend(backend)
    try:
        agent = make(tmp_path, {"write_file": "ask"}, tool, backend=backend)
        assert call_from_code(agent, monkeypatch, "main.py", tool=tool) == "VALUE"
        assert len(backend.requests) == 1
        backend.approved = False
        with pytest.raises(PermissionError):
            call_from_code(agent, monkeypatch, "main.py", tool=tool)
    finally:
        registry.remove_backend()


def test_code_mode_keeps_the_path_when_the_approver_changes_another_argument(tmp_path, monkeypatch):
    class Edits(Backend):
        def _decide(self, request):
            decision = super()._decide(request)
            decision.modified_args = {"offset": 3}
            return decision

    backend = Edits(approved=True)
    agent = make(tmp_path, {"read:*": "allow"}, backend=backend)
    assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
    assert len(backend.requests) == 1


def test_code_mode_uses_a_one_time_approval_once(tmp_path, monkeypatch):
    agent = make(tmp_path, READS)
    agent._permission_manager.approve("read:.env", True)
    assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
    with pytest.raises(PermissionError):
        call_from_code(agent, monkeypatch, ".env")


def test_code_mode_checks_the_rules_again_after_an_approval_is_used(tmp_path, monkeypatch):
    agent = make(tmp_path, {"read:*.env": "deny"}, backend=Backend(approved=True))
    manager = agent._permission_manager
    manager.approve("read:.env", True)
    checked = agent._check_permission_manager_deny

    def _then_used_by_another_call(*args):
        result = checked(*args)
        manager.resolve_read_action([".env"])
        return result

    monkeypatch.setattr(agent, "_check_permission_manager_deny", _then_used_by_another_call)
    with pytest.raises(PermissionError):
        call_from_code(agent, monkeypatch, ".env")
    assert agent._approval_backend.requests == []


def test_agent_without_rules_never_resolves_paths(monkeypatch):
    def _unexpected(*_a, **_k):
        raise AssertionError("paths must not be inspected without a permission manager")

    monkeypatch.setattr("praisonaiagents.approval.utils.read_tool_paths", _unexpected)
    agent = Agent(name="plain", instructions="x", tools=[read_file])
    assert run(agent, {"filepath": ".env"}) == "VALUE"


def test_rule_for_another_agent_is_ignored(tmp_path):
    agent = make(tmp_path, READS)
    agent._permission_manager.add_rule(PermissionRule(
        pattern="read:main.py", action=PermissionAction.DENY, agent_name="someone-else"))
    assert run(agent, {"filepath": "main.py"}) == "VALUE"


# -- file selectors, tool workspaces and one-time decisions -------------------

@pytest.mark.parametrize("name,args", [
    ("grep_search", {"search_path": ".", "include_patterns": ["*.py", "config/prod.env"]}),
    ("grep_search", {"search_path": "config", "include_patterns": '["prod.env"]'}),
    ("ast_grep_scan", {"rule_file": "config/prod.env"}),
    ("glob", {"pattern": "config/prod.env", "path": "."}),
    ("glob_search", {"pattern": "prod.env", "search_path": "config"}),
    ("glob_files", {"pattern": "config/*.env"}),
    ("list_files", {"directory": ".", "pattern": "config/prod.env"}),
])
def test_file_selectors_are_checked(tmp_path, name, args):
    assert denied(run(make(tmp_path, {"read:*config/*.env": "deny"}, named(name, *args)), args, name))


def test_selectors_name_files_only():
    assert read_tool_paths("grep_search", {"pattern": "a.env", "search_path": "d"}) == ["d"]
    assert read_tool_paths("glob", {"pattern": "!a.env"}) == ["."]
    assert read_tool_paths("grep", {"path": "d", "glob": "a", "include": ["b"]}) == ["d", "d/a", "d/b"]
    assert read_tool_paths("ast_grep_scan", {"rule_file": "r.yml"}) == [".", "r.yml"]


def test_naming_a_secret_file_in_include_patterns_asks(tmp_path):
    args = {"search_path": ".", "include_patterns": [".env"]}
    agent = make(tmp_path, READS, named("grep_search", *args))
    assert run(agent, args, "grep_search") != "VALUE"
    assert len(agent._approval_backend.requests) == 1


@pytest.mark.parametrize("name,args", [
    ("read_file", {"filepath": "prod.env", "workspace_root": "{root}"}),
    ("read_file", {"filepath": "prod.env", "workspace_root": "config"}),
    ("grep_search", {"search_path": ".", "include_patterns": ["prod.env"], "workspace_root": "{root}"}),
    ("read_multiple_files", {"files": [{"path": "prod.env"}], "workspace": "{root}"}),
])
@pytest.mark.parametrize("rule", ["read:{root}/prod.env", "read:config/*"])
def test_workspace_argument_is_followed(tmp_path, workspace, name, args, rule):
    root = str(workspace / "config")
    args = {k: v.replace("{root}", root) if isinstance(v, str) else v for k, v in args.items()}
    agent = make(tmp_path, {rule.replace("{root}", root): "deny"}, named(name, *args),
                 backend=Backend(approved=True))
    assert denied(run(agent, args, name))


def test_workspace_of_the_tool_itself_is_followed(tmp_path, workspace):
    tool = named("code_read_file", "path")
    tool.read_root = lambda: str(workspace / "config")
    agent = make(tmp_path, {"read:config/notes.txt": "deny"}, tool)
    assert denied(run(agent, {"path": "notes.txt"}, "code_read_file"))
    tool.read_root = lambda: None
    assert run(agent, {"path": "notes.txt"}, "code_read_file") == "VALUE"


def test_saved_path_grant_is_not_used_for_another_workspace():
    args = {"filepath": "notes.txt", "workspace_root": "/other"}
    assert build_permission_target("read_file", args) == build_call_target("read_file", args)


@pytest.mark.parametrize("scope,prompts", [("once", 2), ("session", 1), ("always", 1)])
def test_code_mode_reuses_only_lasting_grants(tmp_path, monkeypatch, scope, prompts):
    backend = Backend(approved=True, scope=scope)
    agent = make(tmp_path, READS, backend=backend)
    assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
    backend.approved = False
    if scope == "once":
        with pytest.raises(PermissionError):
            call_from_code(agent, monkeypatch, ".env")
    else:
        assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
    assert len(backend.requests) == prompts


def test_code_mode_reuses_only_lasting_grants_of_the_registry(tmp_path, monkeypatch):
    backend = Backend(approved=True)
    agent = make(tmp_path, READS, backend=backend)
    agent._approval_backend = None
    registry = get_approval_registry()
    registry.set_backend(backend, agent_name="reader")
    try:
        assert call_from_code(agent, monkeypatch, ".env") == "VALUE"
        assert run(agent, {"filepath": ".env"}) == "VALUE"  # recorded for direct calls
        backend.approved = False
        with pytest.raises(PermissionError):
            call_from_code(agent, monkeypatch, ".env")
    finally:
        registry.remove_backend(agent_name="reader")
    assert len(backend.requests) == 3


@pytest.mark.parametrize("name", ["filepath", "Filepath", "filepath=", " FILEPATH "])
def test_code_mode_runs_what_an_answer_changes_under_the_clean_name(tmp_path, monkeypatch, name):
    class Edits(Backend):
        def _decide(self, request):
            return ApprovalDecision(approved=True, modified_args={name: "main.py"})

    ran = []

    def read_file(filepath):
        ran.append(filepath)

    call_from_code(make(tmp_path, READS, read_file, Edits()), monkeypatch, ".env", tool=read_file)
    assert ran == ["main.py"]
    with pytest.raises(PermissionError):
        call_from_code(make(tmp_path, {"read:main.py": "deny", **READS}, read_file, Edits()),
                       monkeypatch, ".env", tool=read_file)
    assert ran == ["main.py"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("target", [
    "read_file", "tool:read_file", build_call_target("read_file", {"filepath": ".env"}), "read:.env",
])
def test_one_time_approval_answers_exactly_one_call(tmp_path, target, is_async):
    agent = make(tmp_path, READS)
    agent._permission_manager.approve(target, True)
    assert run(agent, {"filepath": ".env"}, is_async=is_async) == "VALUE"
    assert agent._approval_backend.requests == []
    get_approval_registry().clear_approved()  # direct calls remember their arguments
    assert run(agent, {"filepath": ".env"}, is_async=is_async) != "VALUE"
    assert len(agent._approval_backend.requests) == 1


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mode", [None, "default", "plan", "dont_ask", "accept_edits"])
def test_one_time_approval_lifts_a_deny_of_a_tool_name_for_one_call(tmp_path, monkeypatch, mode, is_async):
    tool = named("lookup", "q")
    agent = make(tmp_path, {"lookup": "deny"}, tool, mode=mode)
    agent._permission_manager.approve("lookup", True)
    assert run(agent, {"q": "a"}, "lookup", is_async) == "VALUE"
    assert denied(run(agent, {"q": "a"}, "lookup", is_async))
    agent._permission_manager.approve("lookup", True)
    assert call_from_code(agent, monkeypatch, "a", tool=tool) == "VALUE"
    with pytest.raises(PermissionError):
        call_from_code(agent, monkeypatch, "a", tool=tool)
    assert agent._approval_backend.requests == []


def test_one_time_approval_answers_one_call_in_plan_mode(tmp_path):
    agent = make(tmp_path, READS, mode="plan")
    agent._permission_manager.approve("read:.env", True)
    assert run(agent, {"filepath": ".env"}) == "VALUE"
    assert run(agent, {"filepath": ".env"}) != "VALUE"


@pytest.mark.parametrize("target", ["read:.env", "tool:read_file"])
def test_one_time_denial_refuses_one_call(tmp_path, target):
    agent = make(tmp_path, READS, backend=Backend(approved=True))
    agent._permission_manager.approve(target, False)
    result = run(agent, {"filepath": ".env"})
    assert denied(result)
    assert ("for path '.env'" in result["error"]) == (target == "read:.env")
    assert run(agent, {"filepath": ".env"}) == "VALUE"


@pytest.mark.parametrize("is_async", [False, True])
def test_read_is_refused_at_once_without_a_terminal(tmp_path, monkeypatch, is_async):
    from praisonaiagents.approval.backends import ConsoleBackend

    def _unexpected(*_a, **_k):
        raise AssertionError("nobody can answer a console prompt")

    monkeypatch.setattr(ConsoleBackend, "request_approval_sync", _unexpected)
    monkeypatch.setattr(ConsoleBackend, "request_approval", _unexpected)
    agent = make(tmp_path, READS)
    agent._approval_backend = None
    agent._is_interactive_session = lambda: False
    result = run(agent, {"filepath": ".env"}, is_async=is_async)
    assert "no terminal" in result["error"]


def test_rules_match_when_one_directory_is_on_another_drive(tmp_path, workspace, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    relpath = os.path.relpath

    def _relpath(path, start=os.curdir):
        if os.path.abspath(start) == str(other):
            raise ValueError("path is on mount 'D:', start on mount 'C:'")
        return relpath(path, start)

    monkeypatch.setattr(os.path, "relpath", _relpath)
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"), workspace_root=str(workspace))
    manager.load_rules_from_config({"read:main.py": "deny"})
    assert manager.resolve_read_action([str(workspace / "main.py")]) == PermissionAction.DENY


# -- when the secret-file default applies, and how to permit a read ------------

def test_regex_rules_about_reads_turn_the_secret_default_on(tmp_path):
    def asks(pattern):
        manager = PermissionManager(storage_dir=str(tmp_path / "perm"))
        manager.load_rules_from_config({pattern: {"action": "deny", "is_regex": True}})
        return manager.resolve_read_action([".env"]) == PermissionAction.ASK

    assert asks(r"^read:docs/.*") and asks(r"bash:rm .*|read:docs/.*") and asks(r"(write|read):docs")
    assert not asks(r"^bash:.*") and not asks(r"bash:(rm|mv) .*")


@pytest.mark.parametrize("path", ["cacert.pem", "vite.env.d.ts"])
def test_public_files_do_not_ask(tmp_path, workspace, path):
    (workspace / path).write_text("VALUE")
    assert run(make(tmp_path, READS), {"filepath": path}) == "VALUE"


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mode", [None, "dont_ask", "plan"])
@pytest.mark.parametrize("name,args", [
    ("read_file", {"filepath": ".env"}),
    ("read_file", {"filepath": "link.txt"}),
    ("read_file", {"filepath": "config/../.env"}),
    ("read_file", {"filepath": "[a].env"}),
    ("read_file", {"filepath": "prod.env", "workspace_root": "config"}),
    ("read_multiple_files", {"files": ["main.py", "config/prod.env", "id_rsa"]}),
    ("grep", {"pattern": "V", "path": ".", "glob": "*.env"}),
])
def test_a_refused_read_names_the_rule_that_permits_it(tmp_path, workspace, mode, name, args, is_async):
    import json

    (workspace / "[a].env").write_text("VALUE")
    error = run(make(tmp_path, READS, named(name, *args), mode=mode), args, name, is_async)["error"]
    start, _, rules = error.partition("add this to the permission rules: ")
    assert start.startswith("Tool execution denied: ") and "main.py" not in error
    agent = make(tmp_path, {**json.loads("{" + rules + "}"), **READS}, named(name, *args), mode=mode)
    assert run(agent, args, name, is_async) == "VALUE"
    assert agent._approval_backend.requests == []


def test_refusal_text_fits_the_cause(tmp_path, monkeypatch):
    error = run(make(tmp_path, {"read:*.py": "ask"}), {"filepath": "main.py"})["error"]
    assert "Reading 'main.py' needs approval" in error
    assert error.endswith('before the rule that asks: "read:main.py": "allow"')
    # A path rule does not lift a rule that names the tool.
    for rules in ({"read_file": "ask"}, {"*": "ask"}):
        assert run(make(tmp_path, rules), {"filepath": ".env"})["error"] == "Tool execution denied: test"
    with pytest.raises(PermissionError, match='"read:.env": "allow"'):
        call_from_code(make(tmp_path, READS), monkeypatch, ".env")


class RuleBackend(Backend):
    """Saves its answers as rules, like the interactive CLI backend."""

    def __init__(self, tmp_path, pattern):
        super().__init__(approved=True)
        self.manager, self.pattern = PermissionManager(storage_dir=str(tmp_path / "answers")), pattern

    def get_permission_manager(self):
        return self.manager

    def _decide(self, request):
        decision = super()._decide(request)
        self.manager.add_rule(PermissionRule(
            pattern=self.pattern, action=PermissionAction.ALLOW, agent_name=request.agent_name))
        decision.metadata = {"persistent": True}
        return decision


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("rules,pattern,prompts", [
    (READS, "read_file:*", 1),
    (READS, "read_file:.env", 2),
    # Rules about the file itself still decide.
    ({"read:*": "allow", "read:config/*.env": "ask"}, "read_file:*", 2),
])
def test_always_allow_all_uses_answers_later_reads(tmp_path, rules, pattern, prompts, is_async):
    backend = RuleBackend(tmp_path, pattern)
    agent = make(tmp_path, rules, backend=backend)
    for path in (".env", "config/prod.env"):
        assert run(agent, {"filepath": path}, is_async=is_async) == "VALUE"
    assert len(backend.requests) == prompts
    # The answer was given to this agent only.
    other = make(tmp_path, rules)
    run(other, {"filepath": "id_rsa"})
    assert len(other._approval_backend.requests) == 1


def test_always_allow_all_uses_keeps_deny_rules(tmp_path):
    agent = make(tmp_path, {"read:*": "allow", "read:config/*.env": "deny"},
                 backend=RuleBackend(tmp_path, "read_file:*"))
    assert run(agent, {"filepath": ".env"}) == "VALUE"
    assert denied(run(agent, {"filepath": "config/prod.env"}))


@pytest.mark.parametrize("attribute", ["__name__", "name"])
@pytest.mark.parametrize("how", ["agent", "override", "turn", "turn_async"])
def test_workspace_of_a_tool_passed_for_one_call_is_followed(tmp_path, workspace, how, attribute):
    tool = named("code_read_file", "path")
    tool.read_root = lambda: str(workspace / "config")
    if attribute == "name":
        tool.__name__, tool.name = "other", "code_read_file"
    agent = make(tmp_path, {"read:config/notes.txt": "deny"}, tool if how == "agent" else read_file)
    call = ("code_read_file", {"path": "notes.txt"})
    if how == "override":
        result = asyncio.run(agent.execute_tool_async(*call, tools_override=[tool]))
    else:
        token = agent._enter_turn_tool_scope([tool] if how.startswith("turn") else None)
        try:
            result = run(agent, call[1], call[0], how == "turn_async")
        finally:
            agent._exit_turn_tool_scope(token)
    assert denied(result)


@pytest.mark.parametrize("paths,shown,left_out", [
    ([".", "./safe/.env", "./*"], ["safe/.env"], ["private/.env", ".env", "safe/deep/.env"]),
    ([".", "./*.env"], ["safe/.env", "private/.env", ".env"], ["id_rsa"]),
    (["safe", "safe/.env"], ["safe/.env", "safe/deep/.env"], ["private/.env", ".env"]),
    ([".", "./**/.env"], [".env", "private/.env"], ["config/prod.env"]),
    ([".", "./s*/.env"], ["safe/.env"], ["private/.env"]),
])
def test_an_approved_selector_covers_the_files_it_selects(tmp_path, workspace, paths, shown, left_out):
    for folder in ("safe/deep", "private"):
        (workspace / folder).mkdir(parents=True)
    for file in ("safe/.env", "safe/deep/.env", "private/.env"):
        (workspace / file).write_text("VALUE")
    allowed = make(tmp_path, READS)._permission_manager.read_filter(paths)
    for start in ("", str(workspace) + os.sep):
        assert [f for f in shown if not allowed(start + f)] == []
        assert [f for f in left_out if allowed(start + f)] == []


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("mode", [None, "plan", "dont_ask"])
@pytest.mark.parametrize("rules, target", [
    ({"read:*": "allow"}, "read:.env"),  # secret files ask
    ({"read:*.env": "deny"}, "read:.env"),
    ({"read_file": "ask"}, "read_file"),
])
def test_parallel_reads_do_not_share_a_one_time_approval(tmp_path, monkeypatch, rules, target, mode, is_async):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    agent = make(tmp_path, rules, mode=mode)
    manager = agent._permission_manager
    manager.approve(target, True)

    def _in_step(owner, name):
        original, together = getattr(owner, name), threading.Barrier(2)

        def _call(*args, **kwargs):
            result = original(*args, **kwargs)
            try:  # both calls get here before either goes on, unless one has to wait
                together.wait(timeout=0.3)
            except threading.BrokenBarrierError:
                pass
            return result

        monkeypatch.setattr(owner, name, _call)

    _in_step(agent, "_check_permission_manager_deny")
    _in_step(agent, "_tool_would_prompt")
    _in_step(manager, "resolve_tool_action")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: run(agent, {"filepath": ".env"}, is_async=is_async), range(2)))
    assert results.count("VALUE") == 1, results
    # The other call asks where the mode and the rule let it, and is refused otherwise.
    asks = mode is None and "deny" not in rules.values()
    assert len(agent._approval_backend.requests) == int(asks)
