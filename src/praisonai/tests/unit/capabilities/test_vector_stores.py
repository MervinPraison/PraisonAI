"""Vector store capabilities call functions LiteLLM has and read its dict replies."""

import asyncio
import inspect

import pytest

pytest.importorskip("litellm")

import litellm
import litellm.vector_stores

from praisonai import capabilities

STORE = {
    "id": "vs_1", "object": "vector_store", "name": "docs", "status": "completed",
    "created_at": 7, "file_counts": {"completed": 2, "total": 2},
}
PAGE = {"data": [{"score": 0.9, "content": [{"type": "text", "text": "hello"}]}]}
FILE = {"id": "file-1", "vector_store_id": "vs_1", "status": "completed", "created_at": 7}


def _patch(monkeypatch, owner, name, reply):
    """Answer the sync function and its async twin; both must exist in LiteLLM."""
    async def _async(**kwargs):
        return reply

    monkeypatch.setattr(owner, name, lambda **kwargs: reply)
    monkeypatch.setattr(owner, "a" + name, _async)


def _call(name, prefix, *args):
    result = getattr(capabilities, prefix + name)(*args)
    return asyncio.run(result) if inspect.iscoroutine(result) else result


@pytest.mark.parametrize("prefix", ["", "a"])
def test_create_returns_the_store(monkeypatch, prefix):
    _patch(monkeypatch, litellm.vector_stores, "create", STORE)
    result = _call("vector_store_create", prefix, "docs")
    assert (result.id, result.status, result.created_at) == ("vs_1", "completed", 7)
    assert result.file_counts["completed"] == 2


@pytest.mark.parametrize("prefix", ["", "a"])
def test_search_returns_the_hits(monkeypatch, prefix):
    _patch(monkeypatch, litellm.vector_stores, "search", PAGE)
    result = _call("vector_store_search", prefix, "vs_1", "hi")
    assert result.results == [{"score": 0.9, "content": [{"type": "text", "text": "hello"}]}]


@pytest.mark.parametrize("prefix", ["", "a"])
def test_file_operations_read_the_reply(monkeypatch, prefix):
    _patch(monkeypatch, litellm, "vector_store_file_create", FILE)
    _patch(monkeypatch, litellm, "vector_store_file_list", {"object": "list", "data": [FILE]})
    _patch(monkeypatch, litellm, "vector_store_file_delete", {"id": "file-1", "deleted": True})

    assert _call("vector_store_file_create", prefix, "vs_1", "file-1").id == "file-1"
    assert [f.id for f in _call("vector_store_file_list", prefix, "vs_1")] == ["file-1"]
    assert _call("vector_store_file_delete", prefix, "vs_1", "file-1") is True
