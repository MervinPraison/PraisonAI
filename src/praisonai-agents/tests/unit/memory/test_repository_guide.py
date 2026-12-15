"""The contribution guide fits the same rules budget as projects using the SDK."""

import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from praisonaiagents.memory.rules_manager import RulesManager


def test_root_guide_fits_default_rules_context(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[5]
    guide = root / "AGENTS.md"
    if not (root / "ARCHITECTURE.md").is_file():
        pytest.skip("requires the monorepo checkout")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    (tmp_path / ".git").mkdir()
    text = guide.read_text(encoding="utf-8")
    (tmp_path / guide.name).write_text(text, encoding="utf-8")
    manager = RulesManager(workspace_path=str(tmp_path), global_rules_path=str(tmp_path / "global"))

    context = manager.build_rules_context()

    assert text.strip() in context, (
        f"The {len(text)}-character root guide was truncated by the default rules budget"
    )
    for target in (
        "ARCHITECTURE.md",
        "src/praisonai-agents/AGENTS.md",
        ".github/PR_MAINTENANCE.md",
        "SECURITY.md",
        "https://github.com/MervinPraison/PraisonAI-Skills",
        "https://github.com/MervinPraison/PraisonAI-Connectors",
        "https://github.com/MervinPraison/PraisonAI-Tools",
        "https://github.com/MervinPraison/PraisonAI-Plugins",
        "https://github.com/MervinPraison/PraisonAIDocs",
    ):
        assert f"]({target})" in context
    local_paths = {
        link.path
        for target in re.findall(r"\]\(([^)]+)\)", text)
        if (link := urlsplit(target)).path and not link.scheme and not link.netloc
    }
    missing_links = sorted(path for path in local_paths if not (root / path).exists())
    assert not missing_links, missing_links
