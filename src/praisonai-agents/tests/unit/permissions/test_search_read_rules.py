"""Searches leave out files that ``read:`` rules or the secret-file default cover."""

import asyncio
import json
import os
import shutil
import subprocess

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.context.fast.search_tools import grep_search
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule
from praisonaiagents.tools import ast_grep_tool, grep
from praisonaiagents.tools.edit_tools import create_edit_tools
from praisonaiagents.tools.path_safety import may_read, read_filter, read_filter_scope, skip_globs

HAS_RG = shutil.which("rg") is not None


class Backend:
    def __init__(self, approved=False):
        self.requests, self.approved = [], approved

    def _decide(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason="test")

    async def request_approval(self, request):
        return self._decide(request)

    def request_approval_sync(self, request, timeout=None):
        return self._decide(request)


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    (root / "private").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.chdir(root)
    for name in ("main.py", "private/notes.py", "prod.env", "id_rsa"):
        (root / name).write_text(f"VALUE = '{name}'\n")
    return root


@pytest.fixture(params=["rg", "python"])
def engine(request, monkeypatch):
    if request.param == "python":
        monkeypatch.setattr("praisonaiagents.tools.search_tools.shutil.which", lambda _name: None)
    elif not HAS_RG:
        pytest.skip("ripgrep is not installed")


def make(tmp_path, rules, *tools, approved=False, mode=None):
    manager = PermissionManager(storage_dir=str(tmp_path / "perm"), workspace_root=os.getcwd())
    manager.load_rules_from_config(rules)
    agent = Agent(name="searcher", instructions="x", tools=list(tools))
    agent._permission_manager = manager
    agent._approval_backend = Backend(approved)
    agent._permission_mode = mode
    return agent


def run(agent, name, args, is_async=False):
    result = (asyncio.run(agent.execute_tool_async(name, args)) if is_async
              else agent.execute_tool(name, args))
    assert read_filter.get() is None
    return result if isinstance(result, str) else json.dumps(result)


async def grep_async(pattern: str, path: str = ".") -> str:
    """Search files."""
    return await asyncio.to_thread(grep, pattern, path)


grep_async.__name__ = "grep"


def search_files(directory: str, pattern: str) -> str:
    """Search files."""
    return create_edit_tools(root=os.getcwd()).search_files(directory, pattern)


CALLS = [
    (grep, "grep", {"pattern": "VALUE"}),
    (grep_async, "grep", {"pattern": "VALUE"}),
    (search_files, "search_files", {"directory": ".", "pattern": "VALUE"}),
    (grep_search, "grep_search", {"search_path": ".", "pattern": "VALUE"}),
]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("tool,name,args", CALLS)
def test_directory_search_leaves_out_covered_files(tmp_path, engine, tool, name, args, is_async):
    agent = make(tmp_path, {"read:private/*": "deny"}, tool)
    out = run(agent, name, args, is_async)
    assert "main.py" in out
    for hidden in ("notes.py", "prod.env", "id_rsa"):
        assert hidden not in out
    assert "3 file(s) skipped by read rules" in out or '"files_skipped_by_read_rules": 3' in out.replace("\\", "")
    assert agent._approval_backend.requests == []


@pytest.mark.parametrize("tool,name,args", CALLS)
def test_nothing_changes_without_rules(tmp_path, engine, tool, name, args):
    agent = Agent(name="plain", instructions="x", tools=[tool])
    out = run(agent, name, args)
    assert "prod.env" in out and "notes.py" in out and "skipped" not in out


def test_count_does_not_depend_on_the_pattern(tmp_path, engine):
    agent = make(tmp_path, {}, grep)
    assert run(agent, "grep", {"pattern": "absent"}) == (
        "No matches found.\n(2 file(s) skipped by read rules)")
    assert run(agent, "grep", {"pattern": "prod"}) == run(agent, "grep", {"pattern": "absent"})


@pytest.mark.parametrize("rules,shown,left_out", [
    ({"read:*.env": "allow"}, ["main.py", "prod.env"], ["id_rsa"]),
    ({"read:*": "allow"}, ["main.py", "notes.py"], ["prod.env", "id_rsa"]),
    ({"read:private/*": "ask"}, ["main.py"], ["notes.py", "prod.env"]),
    ({"read:{ws}/private/notes.py": "deny"}, ["main.py"], ["notes.py"]),
    ({"read:main.py": "allow", "read:*.py": "deny"}, ["main.py"], ["notes.py"]),
])
def test_which_files_a_search_shows(tmp_path, workspace, engine, rules, shown, left_out):
    out = run(make(tmp_path, {k.format(ws=workspace): v for k, v in rules.items()}, grep),
              "grep", {"pattern": "VALUE"})
    assert all(name in out for name in shown)
    assert not any(name in out for name in left_out)


@pytest.mark.parametrize("rules,args,shown,left_out", [
    # One answer covers the ask rule for the directory, but not secret files.
    ({"read:*": "ask"}, {}, ["main.py", "notes.py"], ["prod.env", "id_rsa"]),
    # A rule for part of the tree was not part of the question.
    ({"read:.": "ask", "read:private/*": "ask"}, {}, ["main.py"], ["notes.py"]),
    # Files that the call names were part of the question.
    ({}, {"path": "prod.env"}, ["prod.env"], []),
    ({}, {"glob": "*.env"}, ["prod.env"], []),
])
def test_approved_search(tmp_path, engine, rules, args, shown, left_out):
    agent = make(tmp_path, rules, grep, approved=True)
    out = run(agent, "grep", {"pattern": "VALUE", **args})
    assert len(agent._approval_backend.requests) == 1
    assert all(name in out for name in shown)
    assert not any(name in out for name in left_out)


def test_approval_for_a_glob_keeps_deny_rules(tmp_path, workspace, engine):
    (workspace / "test.env").write_text("VALUE")
    agent = make(tmp_path, {"read:prod.env": "deny"}, grep, approved=True)
    out = run(agent, "grep", {"pattern": "VALUE", "glob": "*.env"})
    assert "test.env" in out and "prod.env" not in out


def test_one_time_approval_is_not_used_by_a_search(tmp_path, engine):
    agent = make(tmp_path, {}, grep)
    agent._permission_manager.approve("read:prod.env", True)
    assert "prod.env" not in run(agent, "grep", {"pattern": "VALUE"})
    assert "prod.env" in run(agent, "grep", {"pattern": "VALUE", "path": "prod.env"})


def test_one_time_approval_does_not_hide_an_ordinary_file(tmp_path, engine):
    agent = make(tmp_path, {}, grep)
    agent._permission_manager.approve("read:main.py", True)
    assert "main.py" in run(agent, "grep", {"pattern": "VALUE"})


def test_regex_rules_and_saved_refusals_apply(tmp_path, engine):
    agent = make(tmp_path, {}, grep)
    agent._permission_manager.add_rule(PermissionRule(r"read:.*notes", PermissionAction.DENY, is_regex=True))
    assert "notes.py" not in run(agent, "grep", {"pattern": "VALUE"})
    agent._permission_manager.clear_rules()
    agent._permission_manager.approve("read:private/*", False, scope="session")
    out = run(agent, "grep", {"pattern": "VALUE"})
    assert "main.py" in out and "notes.py" not in out


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX file names")
@pytest.mark.parametrize("name", [b"a\rb.env", b"a\nb.env", b"caf\xe9.env"])
def test_any_file_name_can_be_left_out(tmp_path, workspace, engine, name):
    try:
        with open(name, "w") as fh:
            fh.write("LEFT = 'out'")
    except OSError:
        pytest.skip("the file system refuses this name")
    out = run(make(tmp_path, {}, grep), "grep", {"pattern": "VALUE|LEFT"})
    assert "main.py" in out and "LEFT" not in out


def test_filter_ends_with_a_failed_or_cancelled_call(tmp_path):
    seen = []

    async def _grep(pattern: str) -> str:
        """Search files."""
        seen.append(may_read("private/notes.py"))
        if pattern == "fail":
            raise ValueError("failed")
        await asyncio.sleep(30)

    _grep.__name__ = "grep"
    agent = make(tmp_path, {"read:private/*": "deny"}, _grep)

    async def _cancel():
        task = asyncio.create_task(agent.execute_tool_async("grep", {"pattern": "wait"}))
        while not seen:
            await asyncio.sleep(0.01)
        assert may_read("private/notes.py")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert may_read("private/notes.py")

    asyncio.run(_cancel())
    for is_async in (False, True):
        try:
            run(agent, "grep", {"pattern": "fail"}, is_async)
        except Exception as exc:  # noqa: BLE001 - only the state afterwards matters
            assert "failed" in str(exc)
        assert read_filter.get() is None
    assert seen == [False] * len(seen) and len(seen) >= 3


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("name", ["copy_file", "move_file"])
def test_copy_and_move_follow_the_read_rule_of_the_source(tmp_path, workspace, name, is_async):
    from praisonaiagents.tools import copy_file, move_file

    agent = make(tmp_path, {"read:private/*": "deny"}, copy_file, move_file, approved=True)
    agent._perm_deny = frozenset()  # as for an agent created with an approval backend
    out = run(agent, name, {"src": "./private/notes.py", "dst": "new.py"}, is_async)
    assert "blocked by permission policy for path" in out and not (workspace / "new.py").exists()
    out = run(agent, name, {"src": "main.py", "dst": "private/new.py"}, is_async)
    assert (workspace / "private" / "new.py").exists(), out


def test_links_need_both_names_permitted(tmp_path, workspace, monkeypatch):
    monkeypatch.setattr("praisonaiagents.tools.search_tools.shutil.which", lambda _name: None)
    (workspace / "alias.txt").symlink_to(workspace / "prod.env")
    (workspace / "named.txt").symlink_to(workspace / "main.py")
    agent = make(tmp_path, {"read:named.txt": "deny"}, grep, search_files)
    for name, args in (("grep", {}), ("search_files", {"directory": "."})):
        out = run(agent, name, {"pattern": "VALUE", **args})
        assert "main.py" in out and "alias.txt" not in out and "named.txt" not in out
        assert "'prod.env'" not in out


def test_bypass_mode_searches_everything(tmp_path, engine):
    agent = make(tmp_path, {"read:private/*": "deny"}, grep, mode="bypass_permissions")
    out = run(agent, "grep", {"pattern": "VALUE"})
    assert "notes.py" in out and "prod.env" in out and "skipped" not in out


def test_other_tools_are_not_filtered(tmp_path):
    def todo_report() -> str:
        """Report."""
        return grep("VALUE")

    assert "notes.py" in run(make(tmp_path, {"read:private/*": "deny"}, todo_report), "todo_report", {})


def test_code_mode_applies_the_same_filter(tmp_path, monkeypatch, engine):
    from types import SimpleNamespace
    from praisonaiagents.tools import python_tools, tool_proxy

    seen = {}
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent = make(tmp_path, {"read:private/*": "deny"}, grep)
    agent._attach_code_execution_tools(
        "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["grep"]))
    out = tool_proxy._invoke_with_approval("grep", grep, ("VALUE",), {}, policy_hook=seen["policy_hook"])
    assert "main.py" in out and "notes.py" not in out and "prod.env" not in out
    assert read_filter.get() is None


ODD_NAMES = ["a b.txt", "end .txt ", "we[i]rd*.txt", "{x,y}.txt", "!bang.txt", "#hash.txt",
             "back\\slash.txt", "q?.txt", "ünï.txt", "-dash.txt", "it's.txt"]


@pytest.mark.skipif(not HAS_RG or os.name == "nt", reason="needs ripgrep and POSIX file names")
@pytest.mark.parametrize("name", ODD_NAMES)
def test_skip_globs_match_exactly_one_file(workspace, name):
    for other in ODD_NAMES + ["plain.txt"]:
        (workspace / other).write_text("VALUE")

    def files(*extra):
        return set(subprocess.run(["rg", "--files", "--null", *extra], capture_output=True,
                                  text=True, check=True, stdin=subprocess.DEVNULL).stdout.split("\0"))

    target = str(workspace / name)
    with read_filter_scope(lambda path: path != target):
        globs, skipped = skip_globs((str(workspace / f) for f in ODD_NAMES), str(workspace))
    assert len(globs) == skipped == 1
    assert files() - files("--glob", globs[0]) == {name}


def test_a_folder_without_readable_files_takes_one_glob(workspace):
    files = [str(workspace / f) for f in (
        "a/x.py", "a/deep/y.py", "b/keep.py", "b/z.py", "b/c/w.py", "top.py")]
    with read_filter_scope(lambda path: path.endswith("keep.py")):
        globs, skipped = skip_globs(files, str(workspace))
    assert sorted(globs) == ["!/a", "!/b/c", "!/b/z.py", "!/top.py"] and skipped == 5


def test_filter_is_scoped():
    with read_filter_scope(lambda path: False):
        assert not may_read("main.py")
    assert may_read("main.py") and skip_globs(iter(["main.py"]), ".") == ([], 0)


@pytest.mark.parametrize("name,args", [
    ("ast_grep_search", {"pattern": "VALUE = $X", "lang": "python"}),
    ("ast_grep_scan", {}),
])
def test_ast_grep_is_told_which_files_to_leave_out(tmp_path, monkeypatch, name, args):
    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="main.py:1:VALUE", stderr="")

    monkeypatch.setattr(ast_grep_tool, "is_ast_grep_available", lambda: True)
    monkeypatch.setattr(ast_grep_tool.subprocess, "run", fake_run)
    tool = getattr(ast_grep_tool, name)
    out = run(make(tmp_path, {"read:private/*": "deny"}, tool), name, args)
    cmd = commands[-1]
    globs = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--globs"}
    assert globs == {"!/private", "!/prod.env", "!/id_rsa"}
    assert cmd.index("--") > max(i for i, arg in enumerate(cmd) if arg == "--globs")
    assert out == "main.py:1:VALUE\n(3 file(s) skipped by read rules)"
    run(Agent(name="plain", instructions="x", tools=[tool]), name, args)
    assert "--globs" not in commands[-1]
