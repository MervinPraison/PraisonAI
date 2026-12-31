"""Tests that manual git-root .praisonai/rules/<name>.md is not shadowed by root AGENTS.md."""

from praisonaiagents.memory.rules_manager import RulesManager


def _make_repo(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "pkg").mkdir(parents=True)
    return repo


def _manager(tmp_path, workspace):
    return RulesManager(
        workspace_path=str(workspace),
        global_rules_path=str(tmp_path / "global"),
    )


def test_gitroot_manual_praisonai_rule_not_shadowed_by_agents_md(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    (repo / "AGENTS.md").write_text("ROOT AGENTS INSTRUCTIONS\n", encoding="utf-8")
    rules_dir = repo / ".praisonai" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "agents.md").write_text(
        "---\nactivation: manual\n---\nMANUAL GITROOT AGENTS RULE\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo / "pkg")

    manager = _manager(tmp_path, repo / "pkg")

    rule = manager.get_rule_by_name("agents")
    assert rule is not None
    assert rule.file_path == str(rules_dir / "agents.md")
    assert rule.activation == "manual"
    assert "MANUAL GITROOT AGENTS RULE" in rule.content

    default_ctx = manager.build_rules_context()
    assert "ROOT AGENTS INSTRUCTIONS" in default_ctx
    assert "MANUAL GITROOT AGENTS RULE" not in default_ctx

    manual_ctx = manager.build_rules_context(include_manual=["agents"])
    assert "ROOT AGENTS INSTRUCTIONS" in manual_ctx
    assert "MANUAL GITROOT AGENTS RULE" in manual_ctx


def test_gitroot_agents_md_still_lookupable_without_colliding_rule(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    (repo / "AGENTS.md").write_text(
        "---\nactivation: manual\n---\nROOT AGENTS ONLY\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(repo / "pkg")

    manager = _manager(tmp_path, repo / "pkg")

    rule = manager.get_rule_by_name("agents")
    assert rule is not None
    assert rule.file_path == str(repo / "AGENTS.md")
    assert "ROOT AGENTS ONLY" in rule.content


def test_workspace_praisonai_rule_still_wins_over_gitroot_rules(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    (repo / "AGENTS.md").write_text("ROOT AGENTS\n", encoding="utf-8")
    for base, text in (
        (repo, "GITROOT RULE"),
        (repo / "pkg", "WORKSPACE RULE"),
    ):
        d = base / ".praisonai" / "rules"
        d.mkdir(parents=True)
        (d / "agents.md").write_text(
            f"---\nactivation: manual\n---\n{text}\n",
            encoding="utf-8",
        )
    monkeypatch.chdir(repo / "pkg")

    manager = _manager(tmp_path, repo / "pkg")
    rule = manager.get_rule_by_name("agents")
    assert rule is not None
    assert "WORKSPACE RULE" in rule.content
