"""Rules on files that tools change: every spelling of a path, and every file of a patch."""

from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval.utils import patch_targets
from praisonaiagents.permissions import PermissionAction, PermissionManager
from praisonaiagents.permissions.manager import set_user_permissions

PATCH = """*** Begin Patch
*** Add File: new.md
hi
*** Update File: ./a.md
@@
a
===
b
*** Delete File: old.md
*** Move File: from.md -> to.md
*** End Patch"""


@pytest.fixture(autouse=True)
def _project(tmp_path, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    for name in ("PRAISONAI_AUTO_APPROVE", "PRAISONAI_WORKSPACE"):
        monkeypatch.delenv(name, raising=False)
    work = tmp_path / "work"
    (work / "docs").mkdir(parents=True)
    (work / "secret.md").write_text("s")
    (work / "link.md").symlink_to("secret.md")
    monkeypatch.chdir(work)
    previous = set_user_permissions(None)
    yield
    set_user_permissions(previous)


def _agent(rules, user=True):
    set_user_permissions(rules if user else None)
    return Agent(instructions="x", approval=None if user else {"permissions": rules})


def _decide(agent, tool, **arguments):
    if agent._check_permission_manager_deny(tool, arguments):
        return "deny"
    if agent._permission_manager_restriction(tool, arguments) == PermissionAction.ASK:
        return "ask"
    return "allow" if agent._user_rules_allow(tool, arguments) else None


@pytest.mark.parametrize("user", [True, False])
@pytest.mark.parametrize("path", ["secret.md", "./secret.md", "docs/../secret.md", "{work}/secret.md", "link.md"])
@pytest.mark.parametrize("kind, tool, name", [
    ("write", "write_file", "filepath"), ("edit", "edit_file", "filepath"), ("delete", "delete_file", "filepath"),
    ("move", "move_file", "src"), ("copy", "copy_file", "src")])
def test_a_rule_matches_every_spelling_of_a_file(tmp_path, kind, tool, name, path, user):
    path = path.format(work=tmp_path / "work")
    for action in ("deny", "ask"):
        assert _decide(_agent({f"{kind}:secret.md": action}, user), tool, **{name: path}) == action
        assert _decide(_agent({f"{kind}:{tmp_path}/work/secret.md": action}, user), tool, **{name: path}) == action
    assert _decide(_agent({f"{kind}:other.md": "deny"}, user), tool, **{name: path}) is None


@pytest.mark.parametrize("rules, path, expected", [
    ({"write:docs/*": "allow"}, "./docs/a.md", "allow"),
    ({"write:./docs/*": "allow"}, "docs/a.md", "allow"),
    ({"write:./*": "allow"}, "/elsewhere/a.md", None),
    ({"write:link.md": "allow"}, "link.md", "allow"),
    ({"write:link.md": "allow", "write:secret.md": "deny"}, "link.md", "deny"),
    ({"write:docs/*": "allow", "write:*": "deny"}, "docs/../secret.md", "deny"),
    ({"write:docs/*": "allow", "write:*": "deny"}, "docs/a.md", "allow"),
])
def test_an_allow_and_a_limit_on_the_same_file(rules, path, expected):
    agent = _agent(rules)
    agent._permission_manager.workspace_root = None  # the rules alone
    assert _decide(agent, "write_file", filepath=path) == expected


@pytest.mark.parametrize("rules, expected", [
    ({"write:/*": "allow", "write:secret*": "deny"}, "deny"),
    ({"write:{work}/secret.md": "allow", "write:*": "deny"}, "allow"),
])
def test_an_allow_in_another_spelling_gives_way_to_a_limit_that_is_not_broader(tmp_path, rules, expected):
    manager = PermissionManager(storage_dir=str(tmp_path / "store"))
    manager.load_rules_from_config({p.format(work=tmp_path / "work"): a for p, a in rules.items()})
    assert manager.check("write:secret.md").action.value == expected


def test_an_absolute_path_is_seen_from_the_workspace_of_the_agent(tmp_path):
    path = str(tmp_path / "work" / "docs" / "secret.md")
    for rule in ({"write:secret.md": "deny"}, {"write:secret.md": "ask"}):
        agent = _agent(rule)
        assert _decide(agent, "write_file", filepath=path) is None
        agent._workspace = SimpleNamespace(root=tmp_path / "work" / "docs")
        assert _decide(agent, "write_file", filepath=path) == rule["write:secret.md"]


@pytest.mark.parametrize("path", ["./secret.md", "link.md"])
def test_a_one_time_approval_covers_one_call_in_any_spelling(tmp_path, path):
    manager = PermissionManager(storage_dir=str(tmp_path / "store"))
    manager.load_rules_from_config({"write:*": "ask"})
    manager.approve(f"write:{path}", True)
    assert manager.check("write:secret.md" if path[0] == "." else f"write:{path}").is_allowed
    assert manager.check(f"write:{path}").needs_approval


def test_patch_targets():
    expected = ["write:new.md", "edit:./a.md", "delete:old.md", "move:from.md", "write:to.md"]
    assert patch_targets("apply_patch", {"Patch=": PATCH}) == expected
    with_edit = "*** Move File: a.md -> b.md\n@@\na\n===\nb"
    assert patch_targets("apply_patch", {"patch": with_edit}) == ["move:a.md", "write:b.md", "edit:a.md"]
    assert patch_targets("apply_patch", {"patch": "--- a\n+++ b"}) == patch_targets("write_file", {"patch": PATCH}) == []


@pytest.mark.parametrize("name_rule", [{}, {"apply_patch": "allow"}])
@pytest.mark.parametrize("pattern", ["write:new.md", "edit:a.md", "delete:*.md", "move:./from.md", "write:to.md"])
@pytest.mark.parametrize("user", [True, False])
def test_a_rule_on_one_file_of_a_patch_counts(user, pattern, name_rule):
    for action in ("deny", "ask"):
        assert _decide(_agent({**name_rule, pattern: action}, user), "apply_patch", patch=PATCH) == action


@pytest.mark.parametrize("rules, expected", [
    ({"edit:other.md": "deny"}, None),
    ({"write:*": "allow", "edit:*": "allow", "delete:*": "allow", "move:*": "allow"}, None),  # not about the tool
    ({"apply_patch": "allow", "edit:other.md": "deny"}, "allow"),
    ({"apply_patch": "allow", "*": "deny"}, "allow"),
])
def test_other_rules_leave_a_patch_as_it_is(rules, expected):
    assert _decide(_agent(rules), "apply_patch", patch=PATCH) == expected


def test_a_patch_is_judged_by_its_files_when_all_else_is_denied():
    agent = _agent({"edit:a.txt": "allow", "*": "deny"})
    patch = "*** Update File: {}\n@@\na\n===\nb"
    assert not agent._permission_manager.is_denied("apply_patch")
    assert _decide(agent, "apply_patch", patch=patch.format("a.txt")) != "deny"
    assert _decide(agent, "apply_patch", patch=patch.format("b.txt")) == "deny"
    assert _decide(agent, "apply_patch", patch=PATCH) == "deny"
    assert _decide(agent, "apply_patch", patch="not a patch") == "deny"
    named = _agent({"edit:a.txt": "allow", "apply_patch": "deny", "*": "deny"})
    assert _decide(named, "apply_patch", patch=patch.format("a.txt")) == "deny"


@pytest.mark.parametrize("user", [True, False])
@pytest.mark.parametrize("tool", ["copy_file", "move_file"])
@pytest.mark.parametrize("path", ["secret.md", "./secret.md", "docs/../secret.md", "{work}/secret.md", "link.md"])
def test_a_write_rule_counts_for_the_file_that_a_copy_or_move_creates(tmp_path, tool, path, user):
    path = path.format(work=tmp_path / "work")
    for action in ("deny", "ask"):
        assert _decide(_agent({"write:secret.md": action}, user), tool, src="new.md", dst=path) == action
        assert _decide(_agent({f"{tool[:4]}:*": "allow", "write:secret.md": action}, user),
                       tool, src="new.md", dst=path) == action
    assert _decide(_agent({"write:other.md": "deny"}, user), tool, src="new.md", dst=path) is None


@pytest.mark.parametrize("folder", ["docs", "docs/", "./docs"])
def test_a_copy_into_a_folder_keeps_its_name(folder):
    assert _decide(_agent({"write:docs/new.md": "deny"}), "copy_file", src="a/new.md", dst=folder) == "deny"
    assert _decide(_agent({"write:docs/new.md": "deny"}), "copy_file", src="a/old.md", dst=folder) is None


def test_a_catch_all_is_not_about_the_destination():
    rules = {"copy:*": "allow", "read:*": "allow", "*": "deny"}
    assert _decide(_agent(rules), "copy_file", src="a.md", dst="b.md") == "allow"
    assert _decide(_agent({"write:b.md": "deny", **rules}), "copy_file", src="a.md", dst="b.md") == "deny"


@pytest.mark.parametrize("user", [True, False])
@pytest.mark.parametrize("tool, arguments", [
    ("copy_file", {"src": ".env", "dst": "notes.txt"}), ("move_file", {"src": "docs/../.env", "dst": "notes.txt"}),
    ("copy_file", {"src": "keys.txt", "dst": "notes.txt"}), ("lsp_symbols", {"file_path": ".env"})])
def test_a_secret_file_asks_as_a_read_does(tmp_path, tool, arguments, user):
    (tmp_path / "work" / ".env").write_text("K=1")
    (tmp_path / "work" / "keys.txt").symlink_to(".env")
    assert _decide(_agent({"read:*": "allow"}, user), tool, **arguments) == "ask"
    assert _decide(_agent({"read:*": "allow", tool: "allow"}, user), tool, **arguments) == "ask"
    assert _decide(_agent({"read:*": "allow", "read:.env": "allow"}, user), tool, **arguments) != "ask"
    assert _decide(_agent({"bash:git *": "allow"}, user), tool, **arguments) != "ask"


@pytest.mark.parametrize("user", [True, False])
@pytest.mark.parametrize("kind, tool", [
    ("write", "code_write_file"), ("edit", "code_apply_diff"), ("edit", "code_search_replace")])
def test_rules_cover_the_code_tools_from_their_own_workspace(tmp_path, monkeypatch, kind, tool, user):
    monkeypatch.chdir(tmp_path)

    def run(path):
        return path

    run.__name__, run.read_root = tool, lambda: str(tmp_path / "work")
    for path in ("secret.md", "docs/../secret.md", "link.md", str(tmp_path / "work" / "secret.md")):
        for action in ("deny", "ask"):
            for rule in (f"{kind}:secret.md", f"{kind}:{tmp_path}/work/secret.md"):
                agent = _agent({rule: action}, user)
                agent.tools = [run]
                assert _decide(agent, tool, path=path) == action, (rule, path)


def test_a_copy_into_a_folder_of_the_agents_workspace(tmp_path, monkeypatch):
    (tmp_path / "work" / "alias.md").symlink_to("secret.md")
    monkeypatch.chdir(tmp_path)
    for rule, src in (("write:docs/new.md", "new.md"), ("write:docs/secret.md", "alias.md")):
        agent = _agent({rule: "deny"})
        agent._workspace = SimpleNamespace(root=tmp_path / "work")
        assert _decide(agent, "copy_file", src=src, dst="docs") == "deny"
        assert _decide(agent, "copy_file", src="old.md", dst="docs") is None
