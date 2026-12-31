"""Keep the knowledge unit tests off the network.

These are unit tests, but they drove the real embedding path: a socket recorder
showed `tests/unit/knowledge/test_indexing.py` alone reaching api.openai.com
(and raw.githubusercontent.com, litellm's price map). They failed with a 403
from whichever project the ambient key belonged to -- and on a machine with a
funded key they would have quietly spent money instead.

No workflow ran this directory, so neither the network access nor the failures
were visible.
"""

import hashlib
from importlib.util import find_spec

import pytest


def _hashing_vector(text: str, dims: int = 1536):
    """A bag-of-words hashing embedding: no network, but still meaningful.

    A constant-per-document stub is not enough here -- several suites store
    documents and assert that a query retrieves the right one, which needs an
    embedding where lexical overlap raises similarity. Hashing each token into
    a bucket and L2-normalising gives exactly that, deterministically.
    """
    import math
    import re

    vector = [0.0] * dims
    tokens = re.findall(r"[a-z0-9]+", str(text).lower())
    for token in tokens:
        bucket = int(hashlib.sha256(token.encode("utf-8")).hexdigest()[:8], 16) % dims
        vector[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vector))
    if norm:
        vector = [v / norm for v in vector]
    else:
        vector[0] = 1.0
    return vector


@pytest.fixture(autouse=True)
def _isolated_knowledge_store(tmp_path, monkeypatch):
    """Run each test from its own directory.

    ``Knowledge()`` persists to ``<cwd>/.praisonai/knowledge/chroma``. Run from
    the package checkout, that store outlived the run: vectors of one dimension
    left there made later runs fail with "Collection expecting embedding with
    dimension of 256, got 1536".
    """
    monkeypatch.chdir(tmp_path)


def _has_package(name: str) -> bool:
    """Return True if *name* is importable, treating blocked/missing specs as absent."""
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class _WordWindowChunk:
    """Minimal chunk object matching chonkie's ``.text`` attribute."""

    def __init__(self, text: str):
        self.text = text

    def __str__(self) -> str:
        return self.text


class _WordWindowChunker:
    """Deterministic offline chunker used only when optional ``chonkie`` is absent."""

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 0, **kwargs):
        self.chunk_size = max(1, int(chunk_size or 512))
        self.chunk_overlap = max(0, int(chunk_overlap or 0))

    def _chunk_one(self, text: str):
        import re

        tokens = list(re.finditer(r"\S+", text))
        if not tokens:
            return []
        if len(tokens) <= self.chunk_size:
            return [_WordWindowChunk(text)]
        step = max(1, self.chunk_size - min(self.chunk_overlap, self.chunk_size - 1))
        chunks = []
        i = 0
        while i < len(tokens):
            end = min(i + self.chunk_size, len(tokens))
            chunks.append(
                _WordWindowChunk(text[tokens[i].start():tokens[end - 1].end()])
            )
            if end >= len(tokens):
                break
            i += step
        return chunks

    def __call__(self, text):
        if isinstance(text, list):
            return [self._chunk_one(item) for item in text]
        return self._chunk_one(text)


@pytest.fixture
def knowledge_dependencies():
    """Require the optional local vector store for default-backend ingestion.

    ``chonkie`` is handled by ``_offline_chunker_when_chonkie_missing`` so
    non-chonkie ingestion tests still run when only ``chonkie`` is absent.
    """
    if not _has_package("chromadb"):
        pytest.skip("Optional knowledge dependency chromadb is not installed")


@pytest.fixture(autouse=True)
def _offline_chunker_when_chonkie_missing(monkeypatch, request):
    """Provide a lightweight fallback chunker when optional ``chonkie`` is absent.

    When ``chonkie`` is installed this fixture is a no-op so tests exercise the
    real chunker. Suites that specifically verify the missing-chonkie
    ``ImportError`` opt out.
    """
    if _has_package("chonkie"):
        yield
        return
    if request.node.fspath.basename in {
        "test_chunking_embeddings_import.py",
        "test_knowledge_without_chonkie.py",
    }:
        yield
        return
    from praisonaiagents.knowledge.chunking import Chunking

    fallback_map = {name: _WordWindowChunker for name in Chunking.CHUNKER_PARAMS}
    monkeypatch.setattr(Chunking, "SUPPORTED_CHUNKERS", fallback_map)
    yield


@pytest.fixture(autouse=True)
def _no_network_embeddings(monkeypatch, request):
    """Replace the embedding call for every test in this directory.

    Skipped for the suites that install their own embedding double -- those
    assert on failure handling, so a working stub would defeat them.
    """
    if request.node.fspath.basename in {"test_embedding_failure.py",
                                        "test_indexing_reports_failures.py",
                                        "test_provider_resolution.py"}:
        yield
        return
    class _Result:
        def __init__(self, texts, dims):
            self.embeddings = [_hashing_vector(t, dims) for t in texts]
            self.model = "stub-embedder"
            self.dimensions = dims

    def fake_embedding(input, model=None, dimensions=None, **kwargs):
        texts = [input] if isinstance(input, str) else list(input)
        return _Result(texts, dimensions or 1536)

    # The adapters do `from praisonaiagents.embedding import embedding`
    # inside the call, so patching the package attribute is enough and avoids
    # a name collision with a top-level `embedding` on sys.path.
    import importlib
    pkg = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(pkg, "embedding", fake_embedding, raising=False)
    yield
