"""Regression tests for #8429 Gap 3: non-blocking memory prompt building in achat()
and per-instance query embedding reuse in Memory / ChromaMemoryAdapter."""

import asyncio
import contextvars
import importlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from praisonaiagents import Agent
from praisonaiagents.memory.adapters.factories import ChromaMemoryAdapter
from praisonaiagents.memory.memory import Memory


class _BlockingMemory:
    """Memory stub whose context lookup blocks like a remote embedding call."""

    def __init__(self, delay: float = 0.18, ctx_var: contextvars.ContextVar | None = None):
        self.delay = delay
        self.ctx_var = ctx_var
        self.call_threads: list[int] = []
        self.observed_ctx: list[str | None] = []

    def build_cache_optimized_context(self, task_descr: str, **kwargs) -> dict[str, str]:
        self.call_threads.append(threading.get_ident())
        if self.ctx_var is not None:
            self.observed_ctx.append(self.ctx_var.get())
        time.sleep(self.delay)
        return {"stable_prefix": f"remembered:{task_descr}", "cache_boundary": ""}

    def build_context_for_task(self, task_descr: str, **kwargs) -> str:
        return self.build_cache_optimized_context(task_descr, **kwargs)["stable_prefix"]


async def _measure_loop_stall(coro):
    """Run *coro* while a 10ms heartbeat measures the longest event-loop stall."""
    done = False
    max_gap = 0.0
    ticks = 0

    async def _heartbeat():
        nonlocal max_gap, ticks
        last = time.perf_counter()
        while not done:
            await asyncio.sleep(0.01)
            now = time.perf_counter()
            max_gap = max(max_gap, now - last)
            last = now
            ticks += 1

    hb = asyncio.create_task(_heartbeat())
    try:
        result = await coro
    finally:
        done = True
        await hb
    return result, max_gap, ticks


@pytest.mark.asyncio
async def test_achat_openai_route_offloads_memory_build_messages(monkeypatch):
    """_build_messages runs in a worker thread when memory is enabled on OpenAI route."""
    loop_thread = threading.get_ident()
    ctx_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("req_id", default=None)
    mem = _BlockingMemory(delay=0.18, ctx_var=ctx_var)

    agent = Agent(
        name="async-mem-openai",
        instructions="Help the user",
        llm="gpt-4o-mini",
    )
    agent._using_custom_llm = False
    agent.self_reflect = False
    agent._memory_instance = mem

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok-openai", reasoning_content=None))],
        usage=None,
    )
    monkeypatch.setattr(agent, "_execute_unified_achat_completion", AsyncMock(return_value=fake_resp))
    monkeypatch.setattr(agent, "_execute_callback_and_display", MagicMock())
    monkeypatch.setattr(agent, "_persist_message", MagicMock())
    monkeypatch.setattr(agent, "_format_tools_for_completion", MagicMock(return_value=[]))
    monkeypatch.setattr(agent, "_model_supports_prompt_caching", lambda: True)

    token = ctx_var.set("trace-openai-123")
    try:
        result, max_gap, ticks = await _measure_loop_stall(agent.achat("hello", stream=False))
    finally:
        ctx_var.reset(token)

    assert result == "ok-openai"
    assert len(mem.call_threads) == 1
    assert mem.call_threads[0] != loop_thread
    assert mem.observed_ctx == ["trace-openai-123"]
    assert ticks >= 3
    assert max_gap < 0.12, f"event loop stalled for {max_gap:.3f}s"


@pytest.mark.asyncio
async def test_achat_custom_llm_route_offloads_memory_system_prompt(monkeypatch):
    """_build_system_prompt runs in a worker thread when memory is enabled on custom LLM route."""
    loop_thread = threading.get_ident()
    ctx_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("req_id", default=None)
    mem = _BlockingMemory(delay=0.18, ctx_var=ctx_var)

    agent = Agent(
        name="async-mem-custom",
        instructions="Help the user",
        llm="gpt-4o-mini",
    )
    agent._using_custom_llm = True
    agent._memory_instance = mem
    agent.llm_instance = MagicMock()
    monkeypatch.setattr(
        agent,
        "_custom_llm_get_response_with_recovery_async",
        AsyncMock(return_value="ok-custom"),
    )
    monkeypatch.setattr(agent, "_execute_callback_and_display", MagicMock())
    monkeypatch.setattr(agent, "_model_supports_prompt_caching", lambda: True)

    token = ctx_var.set("trace-custom-456")
    try:
        result, max_gap, ticks = await _measure_loop_stall(agent.achat("hello"))
    finally:
        ctx_var.reset(token)

    assert result == "ok-custom"
    assert len(mem.call_threads) == 1
    assert mem.call_threads[0] != loop_thread
    assert mem.observed_ctx == ["trace-custom-456"]
    assert ticks >= 3
    assert max_gap < 0.12, f"event loop stalled for {max_gap:.3f}s"


@pytest.mark.asyncio
async def test_achat_without_memory_keeps_prompt_build_on_caller_thread(monkeypatch):
    """Agents without memory avoid worker-thread overhead for prompt building."""
    loop_thread = threading.get_ident()
    seen_threads: list[int] = []

    agent = Agent(
        name="async-no-mem",
        instructions="Help the user",
        llm="gpt-4o-mini",
    )
    agent._using_custom_llm = True
    agent._memory_instance = None
    agent.llm_instance = MagicMock()
    orig_build = agent._build_system_prompt

    def _recording_build(*args, **kwargs):
        seen_threads.append(threading.get_ident())
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(agent, "_build_system_prompt", _recording_build)
    monkeypatch.setattr(
        agent,
        "_custom_llm_get_response_with_recovery_async",
        AsyncMock(return_value="ok-nomem"),
    )
    monkeypatch.setattr(agent, "_execute_callback_and_display", MagicMock())

    result = await agent.achat("hello")
    assert result == "ok-nomem"
    assert seen_threads == [loop_thread]


class _FakeChromaCollection:
    def query(self, query_embeddings, n_results=5, include=None, where=None):
        return {
            "ids": [["doc-1"]],
            "documents": [["stored fact"]],
            "metadatas": [[{"category": "entity", "quality": 0.9}]],
            "distances": [[0.1]],
        }


def test_chroma_adapter_reuses_query_embedding_across_context_searches_and_turns(monkeypatch):
    """build_context_for_task embeds the same goal once instead of 3x per turn."""
    embed_calls: list[tuple[str, str | None]] = []

    def _fake_embedding(text, model=None, **kwargs):
        embed_calls.append((text, model))
        return SimpleNamespace(embeddings=[[0.25, 0.75]])

    emb_mod = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(emb_mod, "embedding", _fake_embedding, raising=False)

    adapter = object.__new__(ChromaMemoryAdapter)
    adapter.collection = _FakeChromaCollection()
    adapter.configured_embedding_model = "text-embedding-3-small"

    mem = object.__new__(Memory)
    mem.cfg = {}
    mem.verbose = 0
    mem.use_mem0 = False
    mem.use_mongodb = False
    mem.use_rag = False
    mem.use_vector_search = False
    mem.embedding_model = "text-embedding-3-small"
    mem.memory_adapter = adapter
    mem._emit_memory_event = lambda *a, **k: None

    # Turn 1: short_term + long_term + entity all query the same goal text -> 1 embed call.
    ctx1 = mem.build_context_for_task("Summarise quarterly metrics")
    assert "stored fact" in ctx1
    assert len(embed_calls) == 1

    # Turn 2: identical goal text -> 0 additional embed calls.
    ctx2 = mem.build_context_for_task("Summarise quarterly metrics")
    assert ctx2 == ctx1
    assert len(embed_calls) == 1

    # Different query text triggers a new embed call.
    mem.build_context_for_task("Plan next sprint")
    assert len(embed_calls) == 2


def test_legacy_rag_chroma_reuses_query_embedding_and_does_not_cache_failures(monkeypatch):
    """Legacy use_rag chroma_col path also deduplicates query embeddings and retries failures."""
    embed_calls: list[tuple[str, str | None]] = []
    fail_once = {"flag": True}

    def _fake_embedding(text, model=None, **kwargs):
        embed_calls.append((text, model))
        if fail_once["flag"]:
            fail_once["flag"] = False
            return SimpleNamespace(embeddings=[])
        return SimpleNamespace(embeddings=[[0.5, 0.5]])

    emb_mod = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(emb_mod, "embedding", _fake_embedding, raising=False)

    mem = object.__new__(Memory)
    mem.cfg = {}
    mem.verbose = 0
    mem.use_mem0 = False
    mem.use_mongodb = False
    mem.use_rag = True
    mem.use_vector_search = False
    mem.embedding_model = "text-embedding-3-small"
    mem.chroma_col = _FakeChromaCollection()
    mem.memory_adapter = None
    mem._uses_configured_chroma = lambda: True
    mem._emit_memory_event = lambda *a, **k: None

    # First call fails (empty embeddings) -> must NOT be cached; subsequent calls succeed once and reuse.
    assert mem.search_short_term("goal text") == []
    assert len(embed_calls) == 1

    ctx = mem.build_context_for_task("goal text")
    assert "stored fact" in ctx
    assert len(embed_calls) == 2


def test_query_embedding_cache_isolates_models_and_evicts_lru(monkeypatch):
    """Cache keys include model name and evict oldest entries past maxsize."""
    embed_calls: list[tuple[str, str | None]] = []

    def _fake_embedding(text, model=None, **kwargs):
        embed_calls.append((text, model))
        return SimpleNamespace(embeddings=[[1.0, 2.0] if model == "m1" else [3.0, 4.0]])

    emb_mod = importlib.import_module("praisonaiagents.embedding")
    monkeypatch.setattr(emb_mod, "embedding", _fake_embedding, raising=False)

    adapter = object.__new__(ChromaMemoryAdapter)
    adapter.collection = _FakeChromaCollection()
    adapter.configured_embedding_model = None
    adapter._QUERY_EMBEDDING_CACHE_MAXSIZE = 2

    # Same text under two models -> two separate cache entries.
    v1 = adapter._get_cached_query_embedding("same", "m1")
    v2 = adapter._get_cached_query_embedding("same", "m2")
    assert v1 == [1.0, 2.0] and v2 == [3.0, 4.0]
    assert len(embed_calls) == 2

    # Returning a copy prevents callers from mutating cached entries.
    v1.append(999.0)
    assert adapter._get_cached_query_embedding("same", "m1") == [1.0, 2.0]
    assert len(embed_calls) == 2

    # Inserting a third entry evicts the least-recently-used ("same", "m2").
    adapter._get_cached_query_embedding("other", "m1")
    assert len(embed_calls) == 3
    adapter._get_cached_query_embedding("same", "m1")  # still cached
    assert len(embed_calls) == 3
    adapter._get_cached_query_embedding("same", "m2")  # evicted -> re-embedded
    assert len(embed_calls) == 4
