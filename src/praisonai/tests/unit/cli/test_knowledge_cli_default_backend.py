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


@pytest.mark.parametrize("command", [["index", "note.txt"], ["add", "note.txt"], ["search", "Refunds"]])
def test_unknown_backend_is_refused(stores, command):
    result = runner.invoke(cli.app, [*command, "--backend", "sqlite"])
    assert result.exit_code == 1 and "Unknown backend 'sqlite'" in result.output, result.output
    assert not stores


@pytest.mark.parametrize("installed", [True, False])
@pytest.mark.parametrize("command", [["index", "note.txt"], ["search", "Refunds"]])
def test_missing_chroma_names_what_to_install(stores, monkeypatch, command, installed):
    monkeypatch.setattr("importlib.util.find_spec", lambda name, *a: object() if installed else None)
    result = runner.invoke(cli.app, command)
    assert result.exit_code == 0, result.output
    assert ("pip install 'praisonaiagents[knowledge]'" in result.output) is not installed, result.output


def test_a_failure_is_printed_with_its_brackets(stores, monkeypatch):
    import praisonaiagents.knowledge as core

    def fail(self, *args, **kwargs):
        raise ImportError("pip install 'praisonaiagents[knowledge]'")

    monkeypatch.setattr(core.Knowledge, "add", fail)
    assert "praisonaiagents[knowledge]" in runner.invoke(cli.app, ["index", "note.txt"]).output


@pytest.mark.parametrize("command", ["index", "add"])
@pytest.mark.parametrize("sources,failed", [
    (["missing.txt"], 1),
    (["note.txt", "missing.txt"], 1),
    (["missing.txt", "empty_folder"], 2),
])
def test_a_source_that_is_not_stored_fails_the_command(stores, tmp_path, command, sources, failed):
    (tmp_path / "empty_folder").mkdir()
    result = runner.invoke(cli.app, [command, *sources])
    assert result.exit_code == 1, result.output
    assert f"{failed} failed source(s)" in result.output
    assert "Indexing complete" not in result.output and "Error:" not in result.output
    assert ("1 chunks" in result.output) is ("note.txt" in sources)  # the others are still stored


@pytest.fixture
def configs(tmp_path, monkeypatch):
    """Record the config each command gives to Knowledge."""
    import praisonaiagents.knowledge as core

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    recorded = []

    class RecordingKnowledge:
        def __init__(self, config=None, verbose=None):
            recorded.append(config)

        def add(self, source, **scope):
            return {"results": [{}]}

        def search(self, query, **kwargs):
            return []

    monkeypatch.setattr(core, "Knowledge", RecordingKnowledge)
    return recorded


CONFIG_COMMANDS = [
    ["index", "note.txt"], ["add", "note.txt"], ["search", "Refunds"], ["search", "Refunds", "--hybrid"],
]


@pytest.mark.parametrize("command", CONFIG_COMMANDS)
def test_config_file_wins_over_the_options(configs, tmp_path, command):
    (tmp_path / "c.yaml").write_text("knowledge: {vector_store: {provider: x}, retrieval: {strategy: y}}\n")
    result = runner.invoke(cli.app, [*command, "--config", "c.yaml"])
    assert result.exit_code == 0, result.output
    assert configs == [{"vector_store": {"provider": "x"}, "retrieval": {"strategy": "y"}}]


@pytest.mark.parametrize("text", ["", "- knowledge\n", "knowledge:\n"], ids=["empty", "list", "bare_key"])
@pytest.mark.parametrize("command", CONFIG_COMMANDS)
def test_config_file_without_settings_counts_as_none(configs, tmp_path, command, text):
    (tmp_path / "c.yaml").write_text(text)
    assert runner.invoke(cli.app, command).exit_code == 0
    result = runner.invoke(cli.app, [*command, "--config", "c.yaml"])
    assert result.exit_code == 0, result.output
    assert configs[1] == configs[0]


@pytest.mark.parametrize("command", CONFIG_COMMANDS)
def test_broken_config_file_is_reported(configs, tmp_path, command):
    (tmp_path / "c.yaml").write_text("knowledge: [\n")
    result = runner.invoke(cli.app, [*command, "--config", "c.yaml"])
    assert result.exit_code == 1 and "Error:" in result.output, result.output
    assert not configs
