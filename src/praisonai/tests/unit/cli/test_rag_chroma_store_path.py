"""Assert praisonai rag CLI uses get_knowledge_store_path for chroma."""
import os
import tempfile

import pytest
from typer.testing import CliRunner

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import praisonaiagents.knowledge as knowledge_module
import praisonai.cli.commands.rag as rag
from praisonai_code.cli.configuration.paths import get_knowledge_store_path


@pytest.fixture
def src_dir():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "x.md"), "w", encoding="utf-8") as fh:
            fh.write("test chunk\n")
        yield d


def test_rag_index_chroma_path_matches_unified_retrieval(src_dir, monkeypatch):
    seen = {}

    class _K:
        def __init__(self, config=None, verbose=False):
            seen["config"] = config

        def add(self, source):
            return {"results": ["id1"]}

    monkeypatch.setattr(knowledge_module, "Knowledge", _K)
    runner = CliRunner()
    result = runner.invoke(rag.app, ["index", src_dir, "-c", "docs-e2e"])
    assert result.exit_code == 0, result.output
    path = seen["config"]["vector_store"]["config"]["path"]
    assert path == get_knowledge_store_path("docs-e2e")