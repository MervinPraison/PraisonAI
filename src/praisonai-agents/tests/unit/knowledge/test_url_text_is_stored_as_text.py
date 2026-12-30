"""Text fetched from a page is stored as text, whatever its last word is."""

from types import SimpleNamespace

import pytest

from praisonaiagents.knowledge.knowledge import Knowledge

httpx = pytest.importorskip("httpx")


class _Store:
    """Keeps what it is given; ``refuse`` names texts that fail to be stored."""

    def __init__(self, refuse=()):
        self.texts, self.refuse = [], refuse

    def add(self, messages, **_):
        text = messages[0]["content"]
        if text in self.refuse:
            return []
        self.texts.append(text)
        return {"results": [{"id": str(len(self.texts))}]}


def _knowledge(monkeypatch, chunks, refuse=()):
    from praisonaiagents.tools import url_safety

    monkeypatch.setattr(url_safety, "is_safe_http_url", lambda url: True)
    monkeypatch.setattr(url_safety, "safe_fetch", lambda url: httpx.Response(
        200, text="page", headers={"content-type": "text/html"}, request=httpx.Request("GET", url)))
    kb = Knowledge()
    # cached_property values: no vector store, converter or tokenizer needed.
    kb.__dict__["memory"] = _Store(refuse)
    kb.__dict__["markdown"] = SimpleNamespace(
        convert_stream=lambda *a, **k: SimpleNamespace(text_content="\n".join(chunks)))
    kb.__dict__["chunker"] = SimpleNamespace(chunk=str.splitlines)
    return kb


def test_chunk_that_names_an_existing_file_is_kept_as_written(monkeypatch, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("the text of the local file")
    kb = _knowledge(monkeypatch, [str(notes), "Download the manual.pdf"])

    result = kb.add("https://example.com/page")

    assert kb.memory.texts == [str(notes), "Download the manual.pdf"]
    assert len(result["results"]) == 2
    assert result["failed_chunks"] == 0


def test_chunks_that_were_not_stored_are_counted(monkeypatch):
    kb = _knowledge(monkeypatch, ["one", "two", "three"], refuse=("two",))

    result = kb.add("https://example.com/page")

    assert (result["failed_chunks"], result["attempted_chunks"]) == (1, 3)


def test_a_page_of_which_nothing_was_stored_is_an_error(monkeypatch):
    kb = _knowledge(monkeypatch, ["one", "two"], refuse=("one", "two"))

    with pytest.raises(RuntimeError, match="all 2 chunk"):
        kb.add("https://example.com/page")


def test_a_page_that_fails_does_not_cost_the_pages_after_it(monkeypatch):
    kb = _knowledge(monkeypatch, ["one"])
    kb.__dict__["markdown"] = SimpleNamespace(
        convert_stream=lambda *a, url, **k: SimpleNamespace(text_content="" if "empty" in url else url))

    with pytest.raises(ValueError, match="No content.*example.com/empty"):
        kb.add(["https://example.com/a", "https://example.com/empty", "https://example.com/b"])
    assert kb.memory.texts == ["https://example.com/a", "https://example.com/b"]
