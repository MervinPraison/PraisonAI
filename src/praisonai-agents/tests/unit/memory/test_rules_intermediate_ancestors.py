"""Root instruction files between the git root and a nested workspace load (#7678).

Precedence: the closer a directory is to the workspace, the higher its
priority, so its text renders first and survives a tight character budget.
"""

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import agent as agent_mod
from praisonaiagents.config import RulesConfig
from praisonaiagents.memory.rules_manager import RulesManager
from praisonaiagents.model_harness import ScriptedModel


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home" / ".praisonai"))
    monkeypatch.setattr(agent_mod, "_RULES_NOTICE_SEEN", set())
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    (root / "AGENTS.md").write_text("ROOT_MARK", encoding="utf-8")
    (root / "packages" / "leaf").mkdir(parents=True)
    (root / "packages" / "AGENTS.md").write_text("MIDDLE_MARK", encoding="utf-8")
    (root / "packages" / "leaf" / "AGENTS.md").write_text("LEAF_MARK", encoding="utf-8")
    (root / "packages" / "sibling").mkdir()
    (root / "packages" / "sibling" / "AGENTS.md").write_text("SIBLING_MARK", encoding="utf-8")
    return root


def _manager(path, tmp_path):
    return RulesManager(workspace_path=str(path), global_rules_path=str(tmp_path / "global"))


def test_root_only_project(repo, tmp_path, monkeypatch):
    monkeypatch.chdir(repo)
    context = _manager(repo, tmp_path).build_rules_context()
    assert context.count("ROOT_MARK") == 1
    for mark in ("MIDDLE_MARK", "LEAF_MARK", "SIBLING_MARK"):
        assert mark not in context


def test_three_level_nested_includes_each_ancestor_once(repo, tmp_path, monkeypatch):
    leaf = repo / "packages" / "leaf"
    monkeypatch.chdir(leaf)
    context = _manager(leaf, tmp_path).build_rules_context()

    for mark in ("ROOT_MARK", "MIDDLE_MARK", "LEAF_MARK"):
        assert context.count(mark) == 1
    assert "SIBLING_MARK" not in context
    # Most specific first.
    assert context.index("LEAF_MARK") < context.index("MIDDLE_MARK") < context.index("ROOT_MARK")


def test_budget_keeps_most_specific(repo, tmp_path, monkeypatch):
    leaf = repo / "packages" / "leaf"
    monkeypatch.chdir(leaf)
    manager = _manager(leaf, tmp_path)
    full = manager.build_rules_context()
    cut = manager.build_rules_context(max_chars=full.index("ROOT_MARK") - 40)
    assert "LEAF_MARK" in cut and "MIDDLE_MARK" in cut
    assert "ROOT_MARK" not in cut


def test_glob_and_manual_semantics_preserved_for_ancestors(repo, tmp_path, monkeypatch):
    (repo / "packages" / "AGENTS.md").write_text(
        "---\nactivation: manual\n---\nMIDDLE_MARK", encoding="utf-8"
    )
    leaf = repo / "packages" / "leaf"
    monkeypatch.chdir(leaf)
    manager = _manager(leaf, tmp_path)
    context = manager.build_rules_context()
    assert "MIDDLE_MARK" not in context
    assert "LEAF_MARK" in context and "ROOT_MARK" in context
    assert [r.content for r in manager.get_manual_rules()] == ["MIDDLE_MARK"]


def test_agent_system_prompt_includes_ancestor_chain(repo, monkeypatch):
    monkeypatch.chdir(repo / "packages" / "leaf")
    model = ScriptedModel(["ok"])
    Agent(instructions="Check project rules", llm=model).start("Read the applicable instructions")
    prompt = model.requests[0].system_prompt
    for mark in ("ROOT_MARK", "MIDDLE_MARK", "LEAF_MARK"):
        assert prompt.count(mark) == 1
    assert "SIBLING_MARK" not in prompt
    assert prompt.index("LEAF_MARK") < prompt.index("MIDDLE_MARK") < prompt.index("ROOT_MARK")


def test_agent_rules_false_loads_nothing(repo, monkeypatch):
    monkeypatch.chdir(repo / "packages" / "leaf")
    model = ScriptedModel(["ok"])
    Agent(instructions="Check project rules", llm=model, rules=False).start("Begin")
    assert "MIDDLE_MARK" not in model.requests[0].system_prompt


def test_shared_instruction_file_is_rendered_once(repo, tmp_path):
    leaf = repo / "packages" / "leaf"
    alias = leaf / "AGENTS.md"
    alias.unlink()
    try:
        alias.symlink_to(repo / "AGENTS.md")
    except OSError:
        pytest.skip("creating a symlink requires permission")

    context = _manager(leaf, tmp_path).build_rules_context()

    assert context.count("ROOT_MARK") == 1
    assert context.index("ROOT_MARK") < context.index("MIDDLE_MARK")


def test_git_override_keeps_selected_root_instructions(repo, tmp_path, monkeypatch):
    workspace = tmp_path / "outside" / "worktree"
    workspace.mkdir(parents=True)
    (workspace / "AGENTS.md").write_text("WORKSPACE_MARK", encoding="utf-8")
    (workspace.parent / "AGENTS.md").write_text("UNRELATED_MARK", encoding="utf-8")
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: repo)

    context = _manager(workspace, tmp_path).build_rules_context()

    assert "ROOT_MARK" in context
    assert "WORKSPACE_MARK" in context
    assert "UNRELATED_MARK" not in context


def test_agent_char_budget_unchanged(repo, monkeypatch):
    monkeypatch.chdir(repo / "packages" / "leaf")
    agent = Agent(instructions="t", model="gpt-4o-mini", rules=RulesConfig(char_budget=60))
    assert len(agent.get_rules_context()) <= 60
