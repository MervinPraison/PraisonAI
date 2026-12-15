"""praisonai rag index passes scope to knowledge.add (#7635)."""
import os
import tempfile

import pytest
from typer.testing import CliRunner

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-real")

import praisonaiagents.knowledge as knowledge_module
import praisonai.cli.commands.rag as rag


@pytest.fixture
def src_dir():
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "doc.md"), "w", encoding="utf-8") as fh:
            fh.write("scope test\n")
        yield d


def test_rag_index_passes_user_id_to_add(src_dir, monkeypatch):
    seen = {}

    class _K:
        def __init__(self, config=None, verbose=False):
            seen["config"] = config

        def add(self, source, **kwargs):
            seen["add_kwargs"] = kwargs
            return {"results": ["id1"]}

    monkeypatch.setattr(knowledge_module, "Knowledge", _K)
    runner = CliRunner()
    result = runner.invoke(rag.app, ["index", src_dir, "-c", "c1", "-u", "tenant-x"])
    assert result.exit_code == 0, result.output
    assert seen.get("add_kwargs", {}).get("user_id") == "tenant-x"


def test_rag_index_scope_from_yaml(src_dir, monkeypatch, tmp_path):
    seen = {}

    class _K:
        def __init__(self, config=None, verbose=False):
            pass

        def add(self, source, **kwargs):
            seen["add_kwargs"] = kwargs
            return {"results": ["id1"]}

    monkeypatch.setattr(knowledge_module, "Knowledge", _K)
    cfg = tmp_path / "k.yaml"
    cfg.write_text("user_id: yaml-tenant\n", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(rag.app, ["index", src_dir, "-f", str(cfg)])
    assert result.exit_code == 0, result.output
    assert seen["add_kwargs"]["user_id"] == "yaml-tenant"