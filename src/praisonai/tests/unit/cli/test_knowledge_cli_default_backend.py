"""`praisonai knowledge` works without --backend, on the store `praisonai rag` reads."""
import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import knowledge as cli
from praisonai.cli.commands.rag import _chroma_store_config

runner = CliRunner()


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Resolve each backend as the core does, but keep the entries in SQLite."""
    import praisonaiagents.knowledge as core
    from praisonaiagents.knowledge.adapters import has_knowledge_adapter

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    used = []

    class LocalKnowledge(core.Knowledge):
        def __init__(self, config=None, verbose=None):
            store = config["vector_store"]
            assert has_knowledge_adapter(store["provider"]), f"invalid provider {store['provider']}"
            used.append(store)
            super().__init__({"vector_store": {"provider": "sqlite", "config": {"db_path": "k.db"}}}, verbose)
            self.__dict__["chunker"] = type("Whole", (), {"chunk": lambda self, text: [text]})()

    monkeypatch.setattr(core, "Knowledge", LocalKnowledge)
    (tmp_path / "note.txt").write_text("Refunds take five days.")
    return used


@pytest.mark.parametrize("command", ["index", "add"])
@pytest.mark.parametrize("scope", [[], ["--user-id", "alice"]])
def test_default_backend_indexes_and_finds(stores, command, scope):
    result = runner.invoke(cli.app, [command, "note.txt", "-c", "docs", *scope])
    assert result.exit_code == 0 and "1 chunks" in result.output, result.output

    result = runner.invoke(cli.app, ["search", "Refunds", "-c", "docs", *scope])
    assert result.exit_code == 0 and "note.txt" in result.output, result.output
    assert stores == [_chroma_store_config("docs")] * 2


def test_scope_given_to_add_is_kept(stores):
    assert runner.invoke(cli.app, ["add", "note.txt", "--user-id", "alice"]).exit_code == 0
    result = runner.invoke(cli.app, ["search", "Refunds", "--user-id", "bob"])
    assert "No results found" in result.output, result.output
