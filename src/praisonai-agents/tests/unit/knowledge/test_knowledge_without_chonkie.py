"""Regression tests verifying knowledge works cleanly when optional ``chonkie`` is absent."""

import re
import sys

import pytest

from praisonaiagents.knowledge import Chunking, Knowledge
from praisonaiagents.knowledge.chunking import normalize_chunker_type

HINT = "pip install 'praisonaiagents[knowledge]'"
HINT_RE = re.escape(HINT)


class _RaisingChonkieBlocker:
    """Meta-path finder that rejects any ``chonkie`` lookup with ModuleNotFoundError."""

    def __init__(self):
        self.attempted = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "chonkie" or fullname.startswith("chonkie."):
            self.attempted.append(fullname)
            raise ModuleNotFoundError(f"No module named '{fullname}'")
        return None


def _block_chonkie(monkeypatch, mode: str):
    for mod in list(sys.modules):
        if mod == "chonkie" or mod.startswith("chonkie."):
            monkeypatch.delitem(sys.modules, mod, raising=False)
    if mode == "sys_modules_none":
        monkeypatch.setitem(sys.modules, "chonkie", None)
        return None
    elif mode == "meta_path_error":
        blocker = _RaisingChonkieBlocker()
        monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
        return blocker
    else:
        raise ValueError(f"Unknown mode: {mode}")


def test_knowledge_and_chunking_init_do_not_import_chonkie(monkeypatch, tmp_path):
    """Constructing Knowledge and Chunking must stay lazy and never import chonkie."""
    blocker = _block_chonkie(monkeypatch, "meta_path_error")

    assert normalize_chunker_type("paragraph") == "recursive"
    chunking = Chunking(chunker_type="recursive", chunk_size=128, chunk_overlap=16)
    assert chunking.chunker_type == "recursive"
    assert chunking.chunk_size == 128

    kb = Knowledge(
        config={
            "vector_store": {
                "provider": "sqlite",
                "config": {"db_path": str(tmp_path / "kb.db")},
            },
            "chunker": {"type": "token", "chunk_size": 256, "chunk_overlap": 32},
        }
    )
    assert kb.chunker.chunker_type == "token"
    assert kb.chunker.chunk_size == 256
    assert blocker.attempted == []
    assert "chonkie" not in sys.modules


@pytest.mark.parametrize("mode", ["sys_modules_none", "meta_path_error"])
def test_chunking_raises_actionable_import_error_without_chonkie(monkeypatch, mode):
    """Chunking.chunk() and semantic embedding_model report the install hint without chonkie."""
    _block_chonkie(monkeypatch, mode)

    with pytest.raises(ImportError, match=HINT_RE):
        Chunking(chunker_type="recursive").chunk("hello world")

    with pytest.raises(ImportError, match=HINT_RE):
        _ = Chunking(chunker_type="semantic").embedding_model


def test_offline_fallback_chunker_indexes_files_without_chonkie(monkeypatch, tmp_path):
    """With the test fallback chunker active, Knowledge indexes files cleanly without chonkie."""
    from .conftest import _WordWindowChunker

    blocker = _block_chonkie(monkeypatch, "meta_path_error")
    fallback_map = {name: _WordWindowChunker for name in Chunking.CHUNKER_PARAMS}
    monkeypatch.setattr(Chunking, "SUPPORTED_CHUNKERS", fallback_map)

    doc = tmp_path / "guide.md"
    doc.write_text(" ".join(f"Token{i}" for i in range(120)))

    kb = Knowledge(
        config={
            "vector_store": {
                "provider": "sqlite",
                "config": {"db_path": str(tmp_path / "kb.db")},
            },
            "chunker": {"type": "recursive", "chunk_size": 40, "chunk_overlap": 0},
        }
    )
    result = kb.add(str(doc), user_id="u1")
    assert len(result["results"]) == 3

    stored = [item.text for item in kb.get_all(user_id="u1").results]
    assert len(stored) == 3
    assert any("Token0" in text for text in stored)
    assert any("Token119" in text for text in stored)
    assert blocker.attempted == []
