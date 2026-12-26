"""Readers that installed packages add through ``praisonai.readers``."""

import logging
from types import SimpleNamespace

import pytest

import praisonai.adapters as adapters
from praisonai.adapters.readers import (
    AutoReader,
    DirectoryReader,
    TextReader,
    register_default_readers,
)
from praisonaiagents.knowledge.readers import Document, get_reader_registry
from praisonaiagents.knowledge.rerankers import RerankerRegistry
from praisonaiagents.knowledge.retrieval import RetrieverRegistry

GROUP = "praisonai.readers"


def _reader(reader_name, *extensions):
    """A reader class whose documents show which reader made them."""

    class PluginReader:
        name = reader_name
        supported_extensions = list(extensions)

        def load(self, source, *, metadata=None):
            return [Document(content=f"read by {reader_name}", metadata=metadata or {})]

        def can_handle(self, source):
            return True

    return PluginReader


def _entry_point(name, reader_class):
    return SimpleNamespace(name=name, load=lambda: reader_class)


@pytest.fixture
def registry(monkeypatch, tmp_path):
    """The process-wide reader registry: empty here, as it was afterwards."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonai.adapters.readers._plugins_loaded", False)
    registry =get_reader_registry()
    states = (registry._readers, registry._extension_map, registry._initialized_readers)
    saved = [dict(state) for state in states]
    registry.clear()
    yield registry
    registry.clear()
    for state, old in zip(states, saved):
        state.update(old)


@pytest.fixture
def install(monkeypatch):
    """Declare plugins; returns the list of groups that were scanned."""

    def _install(*plugins):
        scanned = []

        def entry_points(*, group):
            scanned.append(group)
            return list(plugins) if group == GROUP else []

        monkeypatch.setattr("praisonaiagents.plugins.registry.entry_points", entry_points)
        return scanned

    return _install


@pytest.fixture
def book(tmp_path):
    folder = tmp_path / "books"
    folder.mkdir()
    path = folder / "book.epub"
    path.write_text("raw", encoding="utf-8")
    return path


def _contents(documents):
    return [document.content for document in documents]


def test_auto_reader_uses_the_plugin(registry, install, book):
    install(_entry_point("epub", _reader("epub", ".EPUB")))

    assert _contents(AutoReader().load(str(book))) == ["read by epub"]


def test_directory_reader_uses_the_plugin(registry, install, book):
    install(_entry_point("epub", _reader("epub", "epub")))

    assert _contents(DirectoryReader().load(str(book.parent))) == ["read by epub"]


def test_plugin_is_found_when_the_defaults_were_registered_at_launch(registry, install, book):
    install(_entry_point("epub", _reader("epub", "epub")))
    register_default_readers()

    assert _contents(AutoReader().load(str(book))) == ["read by epub"]


def test_plugin_does_not_replace_a_built_in_reader(registry, install, tmp_path):
    install(_entry_point("text", _reader("text", "txt", "epub")))
    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")

    assert _contents(AutoReader().load(str(note))) == ["hello"]
    assert isinstance(registry.get("text"), TextReader)
    assert "epub" not in registry.list_extensions()


def test_plugin_does_not_replace_a_reader_of_the_application(registry, install, book):
    registry.register("epub", _reader("application", "epub"), ["epub"])
    install(_entry_point("epub", _reader("plugin", "epub")))

    assert _contents(AutoReader().load(str(book))) == ["read by application"]


def test_plugin_does_not_take_over_a_known_extension(registry, install, book):
    install(_entry_point("books", _reader("books", ".PDF", "epub")))

    assert _contents(AutoReader().load(str(book))) == ["read by books"]
    assert registry.list_extensions()["pdf"] == "markitdown"
    assert registry.get("books").name == "books"


def test_built_ins_stay_reserved_when_only_a_custom_text_reader_exists(registry, install, book):
    registry.register("text", _reader("application", "txt"), ["txt"])
    install(
        _entry_point("books", _reader("books", "pdf", "epub")),
        _entry_point("url", _reader("plugin", "xyz")),
    )

    assert _contents(AutoReader().load(str(book))) == ["read by books"]
    assert registry.list_readers() == ["text", "books"]
    assert registry.list_extensions() == {"txt": "text", "epub": "books"}


def test_plugin_cannot_claim_files_by_a_malformed_extension(registry, install, book, caplog):
    install(
        _entry_point("blank", _reader("blank", "", ".")),
        _entry_point("epub", type("Epub", (), {"name": "epub", "supported_extensions": "epub"})),
    )

    with caplog.at_level(logging.WARNING, logger="praisonai.adapters.readers"):
        AutoReader().load(str(book))

    assert "" not in registry.list_extensions()
    assert "e" not in registry.list_extensions()
    assert "blank" in registry.list_readers()
    assert "epub" not in registry.list_readers()
    assert "supported_extensions must be a list" in caplog.text


def test_broken_plugin_is_skipped_with_a_warning(registry, install, book, caplog):
    def _fail():
        raise RuntimeError("boom")

    install(
        SimpleNamespace(name="broken", load=_fail),
        _entry_point("epub", _reader("epub", "epub")),
    )

    with caplog.at_level(logging.WARNING, logger="praisonai.adapters.readers"):
        assert _contents(AutoReader().load(str(book))) == ["read by epub"]

    assert "broken" not in registry.list_readers()
    warnings = [r.getMessage() for r in caplog.records if r.name == "praisonai.adapters.readers"]
    assert len(warnings) == 1
    assert "'broken'" in warnings[0] and "boom" in warnings[0]


def test_register_default_adapters_does_not_scan(registry, install, monkeypatch):
    scanned = install(_entry_point("epub", _reader("epub", "epub")))
    monkeypatch.setattr(adapters, "_defaults_registered", False)
    # The call fills these two as well; give it registries of its own.
    monkeypatch.setattr(RerankerRegistry, "_instance", None)
    monkeypatch.setattr(RetrieverRegistry, "_instance", None)

    adapters.register_default_adapters()

    assert "text" in registry.list_readers()
    assert "epub" not in registry.list_readers()
    assert GROUP not in scanned


def test_scans_once_until_the_registry_is_cleared(registry, install, book):
    scanned = install(_entry_point("epub", _reader("epub", "epub")))

    AutoReader().load(str(book))
    DirectoryReader().load(str(book.parent))
    assert scanned.count(GROUP) == 1

    registry.clear()
    assert _contents(AutoReader().load(str(book))) == ["read by epub"]
    assert scanned.count(GROUP) == 2

    # Also when something else registered the defaults again first.
    registry.clear()
    register_default_readers()
    assert _contents(AutoReader().load(str(book))) == ["read by epub"]
    assert scanned.count(GROUP) == 3


def test_scans_once_without_plugins(registry, install, book):
    scanned = install()

    AutoReader().load(str(book))
    AutoReader().load(str(book))

    assert scanned.count(GROUP) == 1


def test_plugin_that_reads_a_file_on_import_does_not_scan_again(registry, install, book, tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("hello", encoding="utf-8")

    def _load():
        assert _contents(AutoReader().load(str(note))) == ["hello"]
        return _reader("epub", "epub")

    scanned = install(SimpleNamespace(name="epub", load=_load))

    assert _contents(AutoReader().load(str(book))) == ["read by epub"]
    assert scanned.count(GROUP) == 1
