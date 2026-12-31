"""A project folder's rules reach the prompt once, whichever folder the agent runs in."""

import os

import pytest

from praisonaiagents.memory.rules_manager import RulesManager


def _write_rule(directory, name, body):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.md").write_text(f"{body}\n", encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg" / "sub").mkdir(parents=True)
    return repo


def _rules(tmp_path, workspace):
    return RulesManager(workspace_path=str(workspace), global_rules_path=str(tmp_path / "global"))


@pytest.mark.parametrize("cwd", ["pkg", "pkg/sub"])
@pytest.mark.parametrize("folder", [".praisonai/rules", ".claude/rules", ".cursor/rules"])
def test_rule_of_the_workspace_is_loaded_once(tmp_path, monkeypatch, repo, folder, cwd):
    _write_rule(repo / "pkg" / folder, "style", "Use tabs.")
    monkeypatch.chdir(repo / cwd)

    rules = _rules(tmp_path, repo / "pkg")

    assert rules.build_rules_context().count("Use tabs.") == 1
    assert rules.delete_rule(rules.get_all_rules()[0].name, scope=next(iter(rules._rules)).split(":")[0])
    assert rules.build_rules_context() == ""


def test_agent_in_a_subfolder_gets_a_rule_once(tmp_path, monkeypatch, repo):
    from praisonaiagents import Agent

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    _write_rule(repo / "pkg" / ".praisonai" / "rules", "style", "Use tabs.")
    monkeypatch.chdir(repo / "pkg")

    agent = Agent(name="a", instructions="Help.", llm="gpt-4o-mini", rules=True)

    assert agent._build_system_prompt().count("Use tabs.") == 1


@pytest.mark.parametrize("folder", [".praisonai/rules", ".claude/rules"])
def test_nearer_rules_come_first(tmp_path, monkeypatch, repo, folder):
    """The prompt has a size limit, and the last rules are the ones cut."""
    _write_rule(repo / ".claude" / "rules", "root", "Root rule.")
    _write_rule(repo / "pkg" / folder, "outer", "Outer rule.")
    _write_rule(repo / "pkg" / "sub" / folder, "inner", "Inner rule.")
    monkeypatch.chdir(repo / "pkg" / "sub")

    for workspace in (repo / "pkg" / "sub", repo / "pkg"):
        names = [rule.name for rule in _rules(tmp_path, workspace).get_all_rules()]
        assert names == ["inner", "outer", "root"]


def test_rule_with_the_name_of_a_workspace_rule_is_kept(tmp_path, monkeypatch, repo):
    _write_rule(repo / "pkg" / ".praisonai" / "rules", "style", "Use tabs.")
    _write_rule(repo / "pkg" / "sub" / ".praisonai" / "rules", "style", "Use spaces here.")
    monkeypatch.chdir(repo / "pkg" / "sub")

    context = _rules(tmp_path, repo / "pkg").build_rules_context()

    assert context.index("Use spaces here.") < context.index("Use tabs.")


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
def test_linked_rules_folder_is_loaded_once(tmp_path, monkeypatch, repo):
    _write_rule(repo / ".praisonai" / "rules", "style", "Use tabs.")
    (repo / ".claude").mkdir()
    (repo / ".claude" / "rules").symlink_to(repo / ".praisonai" / "rules")
    monkeypatch.chdir(repo)

    assert _rules(tmp_path, repo).build_rules_context().count("Use tabs.") == 1


@pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")
@pytest.mark.parametrize("target", [".claude/rules", "pkg/.praisonai/rules"])
def test_linked_rules_folder_keeps_its_best_priority(tmp_path, monkeypatch, repo, target):
    """A linked rule must not fall behind a long one and out of the size limit."""
    _write_rule(repo / target, "shared", "Use tabs.")
    _write_rule(repo / "pkg" / ".cursor" / "rules", "long", "x" * 11000)
    (repo / "pkg" / ".claude").mkdir()
    (repo / "pkg" / ".claude" / "rules").symlink_to(repo / target)
    monkeypatch.chdir(repo / "pkg")

    rules = _rules(tmp_path, repo / "pkg")

    assert [rule.name for rule in rules.get_all_rules()] == ["shared", "long"]
    assert rules.build_rules_context().count("Use tabs.") == 1
    if target.startswith("pkg"):  # created and deleted as a workspace rule, as without the link
        assert rules.delete_rule("shared", scope="workspace")


@pytest.mark.parametrize("folder", [".praisonai/rules", ".claude/rules"])
@pytest.mark.parametrize("linked", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="symlinks need extra rights on Windows")),
])
def test_the_nearest_rule_of_a_name_wins(tmp_path, monkeypatch, repo, folder, linked):
    """Also when a folder further out links to the nearest one, which then has two places."""
    _write_rule(repo / "pkg" / folder, "style", "Outer rule.")
    _write_rule(repo / "pkg" / "sub" / folder, "style", "Inner rule.")
    if linked:
        (repo / "pkg" / ".cursor").mkdir()
        (repo / "pkg" / ".cursor" / "rules").symlink_to(repo / "pkg" / "sub" / folder)
    monkeypatch.chdir(repo / "pkg" / "sub")

    context = _rules(tmp_path, repo).build_rules_context()

    assert context.count("Inner rule.") == 1
    assert "Outer rule." not in context


def test_deleted_current_directory_keeps_the_workspace_rules(tmp_path, monkeypatch, repo):
    from pathlib import Path

    _write_rule(repo / "pkg" / ".praisonai" / "rules", "style", "Use tabs.")
    rules = _rules(tmp_path, repo / "pkg")

    def gone():
        raise FileNotFoundError("No such file or directory")

    monkeypatch.setattr(Path, "cwd", gone)
    rules.reload()

    assert "Use tabs." in rules.build_rules_context()


@pytest.mark.parametrize("folder", [".claude/rules", ".cursor/rules"])
def test_a_rule_looked_up_by_name_is_the_one_of_the_workspace(tmp_path, monkeypatch, repo, folder):
    _write_rule(repo / ".claude" / "rules", "deploy", "Root script.")
    _write_rule(repo / "pkg" / folder, "deploy", "Package script.")
    monkeypatch.chdir(repo / "pkg")

    assert _rules(tmp_path, repo / "pkg").get_rule_by_name("deploy").content.strip() == "Package script."
