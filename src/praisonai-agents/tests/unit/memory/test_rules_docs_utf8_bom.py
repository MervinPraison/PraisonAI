"""Rule and doc files saved with a UTF-8 BOM keep their frontmatter."""

from pathlib import Path

import pytest

from praisonaiagents.memory.docs_manager import DocsManager
from praisonaiagents.memory.rules_manager import RulesManager


@pytest.fixture
def rules(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(RulesManager, "_find_git_root", lambda self: None)
    return tmp_path


def test_bom_rule_keeps_glob_activation(rules):
    rules_dir = rules / ".praisonai" / "rules"
    rules_dir.mkdir(parents=True)
    (rules_dir / "python.md").write_text(
        '---\ndescription: Python style\nglobs: ["**/*.py"]\nactivation: glob\n---\nUse type hints.\n',
        encoding="utf-8-sig",
    )
    manager = RulesManager(workspace_path=str(rules), global_rules_path=str(rules / "global"))

    rule = manager.get_rule_by_name("python")
    assert rule.activation == "glob"
    assert rule.globs == ["**/*.py"]
    assert rule.description == "Python style"
    assert rule.content == "Use type hints."
    assert [r.name for r in manager.get_active_rules("README.md")] == []
    assert [r.name for r in manager.get_active_rules("src/app.py")] == ["python"]


def test_bom_root_instruction_file_and_import(rules):
    (rules / "shared.md").write_text("Shared instruction", encoding="utf-8-sig")
    (rules / "PRAISON.md").write_text("@./shared.md\nProject rule", encoding="utf-8-sig")
    manager = RulesManager(workspace_path=str(rules), global_rules_path=str(rules / "global"))

    context = manager.build_rules_context()
    assert "Shared instruction" in context
    assert "@./shared.md" not in context
    assert "\ufeff" not in context


def test_bom_doc_keeps_frontmatter(tmp_path):
    docs_dir = tmp_path / ".praisonai" / "docs"
    docs_dir.mkdir(parents=True)
    (docs_dir / "architecture.md").write_text(
        "---\ndescription: Architecture overview\ntags: [design]\n---\nBody\n",
        encoding="utf-8-sig",
    )
    manager = DocsManager(workspace_path=str(tmp_path), global_docs_path=str(tmp_path / "global"))

    doc = manager.get_doc("architecture")
    assert doc.description == "Architecture overview"
    assert doc.tags == ["design"]
    assert doc.content == "Body"
