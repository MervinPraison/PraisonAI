"""``knowledge import`` stores the text in the file and counts what was stored."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("praisonaiagents")


def test_import_keeps_each_text_as_written(tmp_path, monkeypatch):
    from praisonai_code.cli.features.knowledge import KnowledgeHandler
    from praisonaiagents import Knowledge

    notes = tmp_path / "notes.txt"
    notes.write_text("the text of the local file")
    export = tmp_path / "export.json"
    export.write_text(json.dumps({"documents": [
        {"content": str(notes)}, {"memory": "See report.pdf"}, {"text": "refused"}]}))

    stored = []

    def add(messages, **_):
        text = messages[0]["content"]
        if text == "refused":
            return []
        stored.append(text)
        return {"results": [{"id": str(len(stored))}]}

    kb = Knowledge()
    kb.__dict__["memory"] = SimpleNamespace(add=add)
    handler = KnowledgeHandler(workspace=str(tmp_path))
    shown = []
    monkeypatch.setattr(handler, "_get_knowledge", lambda: kb)
    monkeypatch.setattr(handler, "print_status", lambda text, *_: shown.append(text))

    assert handler.action_import([str(export)]) is True

    assert stored == [str(notes), "See report.pdf"]
    assert any("Imported 2 documents" in line for line in shown)
    assert any(line.startswith("1 documents could not") for line in shown)
