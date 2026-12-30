"""Assert praisonai rag CLI uses get_knowledge_store_path for chroma."""
import os
import tempfile

import pytest
from typer.testing import CliRunner

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import praisonaiagents.knowledge as knowledge_module
from praisonai.cli.commands import knowledge
import praisonai.cli.commands.rag as rag


@pytest.fixture
def src_dir():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "x.md"), "w", encoding="utf-8") as fh:
            fh.write("test chunk\n")
        yield d


@pytest.mark.parametrize("project_dir", [".praisonai", ".praison"])
def test_rag_index_preserves_the_existing_collection(src_dir, monkeypatch, tmp_path, project_dir):
    seen = {}
    monkeypatch.chdir(tmp_path)
    (tmp_path / project_dir / "knowledge" / "docs-e2e").mkdir(parents=True)

    class _K:
        def __init__(self, config=None, verbose=False):
            seen["config"] = config

        def add(self, source, **scope):
            return {"results": ["id1"]}

    monkeypatch.setattr(knowledge_module, "Knowledge", _K)
    runner = CliRunner()
    result = runner.invoke(rag.app, ["index", src_dir, "-c", "docs-e2e"])
    assert result.exit_code == 0, result.output
    path = seen["config"]["vector_store"]["config"]["path"]
    assert path == f"./{project_dir}/knowledge/docs-e2e"


def test_knowledge_list_ignores_unrelated_project_directories(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".praisonai" / "knowledge" / "current-docs").mkdir(parents=True)
    (tmp_path / ".praison" / "rag" / "legacy-docs").mkdir(parents=True)
    (tmp_path / ".praisonai" / "unrelated-sessions").mkdir()

    result = CliRunner().invoke(knowledge.app, ["list"])

    assert result.exit_code == 0, result.output
    assert "current-docs" in result.output
    assert "legacy-docs" in result.output
    assert "unrelated-sessions" not in result.output
