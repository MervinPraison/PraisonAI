"""Tests for RAG pipeline."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


class TestDefaultCitationFormatter:
    """Tests for DefaultCitationFormatter."""
    
    def test_format_empty(self):
        """Test formatting empty results."""
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter
        
        formatter = DefaultCitationFormatter()
        citations = formatter.format([])
        assert citations == []
    
    def test_format_single_result(self):
        """Test formatting single result."""
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter
        
        formatter = DefaultCitationFormatter()
        results = [
            {
                "text": "Important finding",
                "score": 0.95,
                "metadata": {"filename": "paper.pdf", "source": "/docs/paper.pdf"}
            }
        ]
        citations = formatter.format(results)
        
        assert len(citations) == 1
        assert citations[0].id == "1"
        assert citations[0].source == "paper.pdf"
        assert citations[0].score == 0.95
    
    def test_citations_use_the_same_source_labels_as_context(self):
        from praisonaiagents.knowledge.models import SearchResultItem
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter

        item = SearchResultItem(text="paper", filename="paper.pdf", source="/docs/paper.pdf")
        results = [
            item,
            {"text": "guide", "source": "docs/guide.md", "metadata": {"source": None}},
            {"text": "notes", "filename": "raw.md", "metadata": {"filename": "notes.md"}},
            {"text": "anonymous"},
        ]
        citations = DefaultCitationFormatter().format(results, start_id=3)
        assert [c.source for c in citations] == ["paper.pdf", "docs/guide.md", "notes.md", "Source 6"]
        assert item.metadata == {}

    def test_format_multiple_results(self):
        """Test formatting multiple results."""
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter
        
        formatter = DefaultCitationFormatter()
        results = [
            {"text": "A", "metadata": {"filename": "a.pdf"}},
            {"text": "B", "metadata": {"filename": "b.pdf"}},
            {"text": "C", "metadata": {"filename": "c.pdf"}},
        ]
        citations = formatter.format(results)
        
        assert len(citations) == 3
        assert citations[0].id == "1"
        assert citations[1].id == "2"
        assert citations[2].id == "3"
    
    def test_format_with_start_id(self):
        """Test formatting with custom start ID."""
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter
        
        formatter = DefaultCitationFormatter()
        results = [{"text": "Content", "metadata": {}}]
        citations = formatter.format(results, start_id=5)
        
        assert citations[0].id == "5"
    
    def test_format_memory_key(self):
        """Test formatting with 'memory' key instead of 'text'."""
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter
        
        formatter = DefaultCitationFormatter()
        results = [{"memory": "Memory content", "metadata": {}}]
        citations = formatter.format(results)
        
        assert citations[0].text == "Memory content"


class TestRAGPipeline:
    """Tests for RAG pipeline class."""

    @pytest.mark.parametrize("formatter_kind", ["default", "instance", "overridden_default"])
    def test_retrieve_tracks_spans_only_for_default_citation_order(self, formatter_kind):
        from praisonaiagents.rag.models import Citation
        from praisonaiagents.rag.pipeline import DefaultCitationFormatter, RAG

        def reverse(results):
            return [
                Citation(id=str(i + 1), source=f"s{i}", text=results[i]["text"])
                for i in reversed(range(len(results)))
            ]

        formatter = DefaultCitationFormatter()
        if formatter_kind == "instance":
            formatter = SimpleNamespace(format=reverse)
        elif formatter_kind == "overridden_default":
            formatter.format = reverse
        knowledge = MagicMock()
        knowledge.search.return_value = [
            {"text": "A", "metadata": {"filename": "a"}, "score": 1.0},
            {"text": "B", "metadata": {"filename": "b"}, "score": 1.0},
        ]
        pack = RAG(knowledge=knowledge, citation_formatter=formatter).retrieve("q")

        if formatter_kind == "default":
            assert [pack.context[start:end] for start, end in pack.metadata["chunk_spans"]] == [
                "A", "B"
            ]
        else:
            assert [citation.source for citation in pack.citations] == ["s1", "s0"]
            assert "chunk_spans" not in pack.metadata
    
    def test_rag_init_defaults(self):
        """Test RAG initialization with defaults."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig
        
        mock_knowledge = MagicMock()
        rag = RAG(knowledge=mock_knowledge)
        
        assert rag.knowledge == mock_knowledge
        assert isinstance(rag.config, RAGConfig)
        assert rag.reranker is None
    
    def test_rag_init_custom_config(self):
        """Test RAG initialization with custom config."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig
        
        mock_knowledge = MagicMock()
        config = RAGConfig(top_k=10, rerank=True)
        rag = RAG(knowledge=mock_knowledge, config=config)
        
        assert rag.config.top_k == 10
        assert rag.config.rerank is True
    
    def test_rag_retrieve(self):
        """Test RAG retrieval."""
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "Result 1", "score": 0.9, "metadata": {}},
            {"text": "Result 2", "score": 0.8, "metadata": {}},
        ]
        
        rag = RAG(knowledge=mock_knowledge)
        results = rag._retrieve("test query")
        
        mock_knowledge.search.assert_called_once()
        assert len(results) == 2
    
    def test_rag_retrieve_with_min_score(self):
        """Test RAG retrieval filters by min_score."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "High", "score": 0.9, "metadata": {}},
            {"text": "Low", "score": 0.3, "metadata": {}},
        ]
        
        config = RAGConfig(min_score=0.5)
        rag = RAG(knowledge=mock_knowledge, config=config)
        results = rag._retrieve("test")
        
        assert len(results) == 1
        assert results[0]["text"] == "High"
    
    def test_rag_retrieve_respects_top_k(self):
        """Test RAG retrieval respects top_k limit."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": f"Result {i}", "score": 0.9, "metadata": {}}
            for i in range(10)
        ]
        
        config = RAGConfig(top_k=3)
        rag = RAG(knowledge=mock_knowledge, config=config)
        results = rag._retrieve("test")
        
        assert len(results) == 3
        mock_knowledge.search.assert_called_once()
        _, search_kwargs = mock_knowledge.search.call_args
        assert search_kwargs.get("limit") == 3

    def test_rag_retrieve_passes_limit_above_store_default(self):
        """top_k above the vector-store default must reach the store as limit (#7976)."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": f"Result {i}", "score": 0.9, "metadata": {}}
            for i in range(40)
        ]

        config = RAGConfig(top_k=40)
        rag = RAG(knowledge=mock_knowledge, config=config)
        pack = rag.retrieve("alpha")

        assert pack.metadata["num_results"] == 40
        assert pack.metadata["top_k"] == 40
        assert mock_knowledge.search.call_args.kwargs.get("limit") == 40

    def test_rag_rerank_requests_wider_candidate_pool(self):
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": f"chunk-{i}", "score": 0.5 + i * 0.01, "metadata": {}}
            for i in range(12)
        ]
        mock_reranker = MagicMock()
        mock_reranker.rerank.side_effect = lambda **kw: kw["results"]

        config = RAGConfig(top_k=3, rerank=True)
        rag = RAG(knowledge=mock_knowledge, config=config, reranker=mock_reranker)
        rag.retrieve("q")

        assert mock_knowledge.search.call_args.kwargs.get("limit") == 12
        rerank_kw = mock_reranker.rerank.call_args.kwargs
        assert len(rerank_kw["results"]) == 12

    def test_query_top_k_override_does_not_duplicate_kwargs(self):
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": f"r{i}", "score": 0.9, "metadata": {}} for i in range(20)
        ]
        mock_llm = MagicMock()
        mock_llm.get_response.return_value = "ok"

        rag = RAG(
            knowledge=mock_knowledge,
            config=RAGConfig(top_k=5),
            llm=mock_llm,
        )
        rag.query("q", top_k=20)
        assert mock_knowledge.search.call_args.kwargs.get("limit") == 20

    def test_store_without_limit_and_rerank_still_works(self):
        """A custom store is asked again without the options it does not take."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        class Store:
            def search(self, query, user_id=None, agent_id=None):
                return [{"text": f"{user_id} {i}", "score": 0.9, "metadata": {}} for i in range(9)]

        pack = RAG(knowledge=Store(), config=RAGConfig(top_k=4)).retrieve("q", user_id="ann", rerank=True)
        assert pack.metadata["num_results"] == 4 and "ann 0" in pack.context

    def test_a_type_error_inside_the_store_is_not_hidden(self):
        from praisonaiagents.rag.pipeline import RAG

        knowledge = MagicMock()
        knowledge.search.side_effect = TypeError("unsupported operand")
        with pytest.raises(TypeError, match="unsupported operand"):
            RAG(knowledge=knowledge).retrieve("q")
        assert knowledge.search.call_count == 1

    def test_rerank_false_forwarded_to_knowledge_search(self):
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = []
        mock_knowledge.config = {
            "reranker": {"provider": "cohere", "default_rerank": True},
        }

        rag = RAG(knowledge=mock_knowledge, config=RAGConfig(top_k=5, rerank=True))
        rag._retrieve("q", rerank=False)
        assert mock_knowledge.search.call_args.kwargs.get("rerank") is False

    @staticmethod
    def _backend_rerank_rag(default_rerank, llm=None):
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        knowledge = MagicMock()
        knowledge.search.return_value = [
            {"text": f"r{i}", "score": 0.9, "metadata": {}} for i in range(40)
        ]
        knowledge.config = {
            "reranker": {"provider": "cohere", "default_rerank": default_rerank},
        }
        return RAG(knowledge=knowledge, config=RAGConfig(top_k=5), llm=llm), knowledge

    @pytest.mark.parametrize("method", ["query", "retrieve", "get_citations", "stream"])
    def test_omitted_rerank_keeps_the_backend_default(self, method):
        rag, knowledge = self._backend_rerank_rag(True, llm=MagicMock())
        result = getattr(rag, method)("q")
        if method == "stream":
            list(result)
        assert "rerank" not in knowledge.search.call_args.kwargs
        assert knowledge.search.call_args.kwargs["limit"] == 20
        if method in ("query", "retrieve"):
            assert result.metadata["reranked"] is True
            assert result.metadata["num_results"] == 5

    def test_stream_keeps_the_search_options_from_the_model(self):
        llm = MagicMock()
        rag, knowledge = self._backend_rerank_rag(True, llm=llm)
        list(rag.stream("q", top_k=7, rerank=False))
        assert knowledge.search.call_args.kwargs["limit"] == 7
        assert llm.mock_calls and not any({"top_k", "rerank"} & set(call.kwargs) for call in llm.mock_calls)

    @pytest.mark.parametrize("method", ["query", "retrieve"])
    @pytest.mark.parametrize("rerank", [True, False])
    def test_metadata_follows_a_per_call_rerank(self, method, rerank):
        rag, knowledge = self._backend_rerank_rag(not rerank, llm=MagicMock())
        result = getattr(rag, method)("q", rerank=rerank)
        assert knowledge.search.call_args.kwargs["rerank"] is rerank
        assert result.metadata["reranked"] is rerank

    @pytest.mark.parametrize("config, call, sent", [
        ({}, {}, None), ({"rerank": True}, {}, True), ({}, {"rerank": False}, False), ({"rerank": False}, {}, False),
    ])
    def test_auto_rag_agent_keeps_the_backend_rerank_default(self, config, call, sent):
        from praisonaiagents.agents.auto_rag_agent import AutoRagAgent

        rag, knowledge = self._backend_rerank_rag(True)
        agent = MagicMock(rag=rag)
        AutoRagAgent(agent=agent, retrieval_policy="always", **config).chat("q", **call)
        assert knowledge.search.call_args.kwargs.get("rerank") is sent

    @pytest.mark.parametrize("config, reranked", [({}, True), ({"rerank": False}, False)])
    @pytest.mark.parametrize("load", [False, True])
    def test_auto_rag_agent_can_turn_the_local_reranker_off(self, config, reranked, load):
        from praisonaiagents.agents.auto_rag_agent import AutoRagAgent, AutoRagConfig
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        knowledge, reranker = MagicMock(), MagicMock()
        knowledge.search.return_value = [{"text": "r", "score": 0.9, "metadata": {}}]
        rag = RAG(knowledge=knowledge, config=RAGConfig(rerank=True), reranker=reranker)
        settings = AutoRagConfig.from_dict(config) if load else AutoRagConfig(**config)
        AutoRagAgent(agent=MagicMock(rag=rag), config=settings).chat("q", force_retrieval=True)
        assert reranker.rerank.called is reranked

    def test_backend_rerank_requests_a_wider_pool(self):
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig

        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = []
        mock_knowledge.config = {
            "reranker": {"provider": "cohere", "default_rerank": True},
        }

        rag = RAG(knowledge=mock_knowledge, config=RAGConfig(top_k=5, rerank=True))
        rag._retrieve("q", top_k=5, rerank=True)
        assert mock_knowledge.search.call_args.kwargs["limit"] == 20
    
    def test_rag_build_prompt(self):
        """Test RAG prompt building."""
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        rag = RAG(knowledge=mock_knowledge)
        
        prompt = rag._build_prompt("What is X?", "Context about X")
        
        assert "What is X?" in prompt
        assert "Context about X" in prompt
    
    def test_rag_query_full_pipeline(self):
        """Test full RAG query pipeline."""
        from praisonaiagents.rag.pipeline import RAG
        
        # Mock knowledge
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "The answer is 42", "score": 0.95, "metadata": {"filename": "guide.pdf"}}
        ]
        
        # Mock LLM
        mock_llm = MagicMock()
        mock_llm.get_response.return_value = "Based on the context, the answer is 42."
        
        rag = RAG(knowledge=mock_knowledge, llm=mock_llm)
        result = rag.query("What is the answer?")
        
        assert "42" in result.answer
        assert len(result.citations) == 1
        assert result.citations[0].source == "guide.pdf"
        assert result.query == "What is the answer?"
        assert "elapsed_seconds" in result.metadata
    
    def test_rag_query_no_results(self):
        """Test RAG query with no results."""
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = []
        
        mock_llm = MagicMock()
        mock_llm.get_response.return_value = "I don't have information about that."
        
        rag = RAG(knowledge=mock_knowledge, llm=mock_llm)
        result = rag.query("Unknown topic")
        
        assert result.citations == []
        assert result.context_used == ""
    
    def test_rag_query_with_reranker(self):
        """Test RAG query with reranker."""
        from praisonaiagents.rag.pipeline import RAG
        from praisonaiagents.rag.models import RAGConfig
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "A", "score": 0.7, "metadata": {}},
            {"text": "B", "score": 0.8, "metadata": {}},
        ]
        
        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = [
            {"text": "B", "score": 0.95, "metadata": {}},
            {"text": "A", "score": 0.6, "metadata": {}},
        ]
        
        mock_llm = MagicMock()
        mock_llm.chat.return_value = "Answer"
        
        config = RAGConfig(rerank=True)
        rag = RAG(knowledge=mock_knowledge, llm=mock_llm, config=config, reranker=mock_reranker)
        result = rag.query("Test")
        
        mock_reranker.rerank.assert_called_once()
        assert result.metadata["reranked"] is True
    
    def test_rag_get_citations(self):
        """Test getting citations without generating answer."""
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "Content", "score": 0.9, "metadata": {"filename": "doc.pdf"}}
        ]
        
        rag = RAG(knowledge=mock_knowledge)
        citations = rag.get_citations("Query")
        
        assert len(citations) == 1
        assert citations[0].source == "doc.pdf"
    
    def test_rag_stream_fallback(self):
        """Test RAG streaming with fallback to non-streaming."""
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "Context", "metadata": {}}
        ]
        
        mock_llm = MagicMock()
        mock_llm.get_response.return_value = "Word1 Word2 Word3"
        # No stream method, should fallback
        del mock_llm.stream
        
        rag = RAG(knowledge=mock_knowledge, llm=mock_llm)
        chunks = list(rag.stream("Question"))
        
        assert len(chunks) > 0
        assert "Word1" in "".join(chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["stream", "astream", "sync_fallback"])
async def test_stream_filters_reach_knowledge_but_not_the_llm(path):
    from praisonaiagents.rag.pipeline import RAG

    class SyncLLM:
        def stream(self, messages, *, temperature):
            yield messages[-1]["content"]

    class AsyncLLM:
        async def astream(self, messages, *, temperature):
            yield messages[-1]["content"]

    knowledge = MagicMock()
    knowledge.search.return_value = [{"text": "selected passage", "metadata": {}}]
    rag = RAG(knowledge=knowledge, llm=AsyncLLM() if path == "astream" else SyncLLM())
    options = {"filters": {"category": "manual"}, "temperature": 0.2}
    if path == "stream":
        chunks = list(rag.stream("question", **options))
    else:
        chunks = [chunk async for chunk in rag.astream("question", **options)]

    assert knowledge.search.call_args.kwargs["filters"] == {"category": "manual"}
    assert "selected passage" in "".join(chunks)


def _named_search_options():
    """Options named by retrieve(), Knowledge.search() and the store protocol, without the scope ids."""
    import inspect
    from praisonaiagents.knowledge.knowledge import Knowledge
    from praisonaiagents.knowledge.protocols import KnowledgeStoreProtocol
    from praisonaiagents.rag.pipeline import RAG

    names = {
        name
        for method in (RAG.retrieve, Knowledge.search, KnowledgeStoreProtocol.search)
        for name, parameter in inspect.signature(method).parameters.items()
        if parameter.kind is not parameter.VAR_KEYWORD
    }
    return sorted(names - {"self", "query", "user_id", "agent_id", "run_id"})


@pytest.mark.asyncio
@pytest.mark.parametrize("option", _named_search_options())
async def test_every_call_sends_a_search_option_to_the_store_only(option):
    from praisonaiagents.rag.pipeline import RAG

    sent = []

    class SyncLLM:
        def get_response(self, prompt, **kwargs):
            sent.append(kwargs)
            return "answer"

        def stream(self, messages, **kwargs):
            sent.append(kwargs)
            yield "answer"

    class AsyncLLM:
        async def astream(self, messages, **kwargs):
            sent.append(kwargs)
            yield "answer"

    knowledge = MagicMock()
    knowledge.search.return_value = [{"text": "passage", "metadata": {}}]
    rag, async_rag = (RAG(knowledge=knowledge, llm=llm) for llm in (SyncLLM(), AsyncLLM()))
    options = {option: {"category": "manual"} if option == "filters" else 1}

    rag.query("q", **options)
    await rag.aquery("q", **options)
    list(rag.stream("q", **options))
    [chunk async for chunk in rag.astream("q", **options)]
    [chunk async for chunk in async_rag.astream("q", **options)]

    assert len(sent) == 5
    assert not [kwargs for kwargs in sent if option in kwargs]
    searches = [call.kwargs for call in knowledge.search.call_args_list]
    assert len(searches) == 5 and all(kwargs == searches[0] for kwargs in searches)
    assert searches[0]["limit" if option == "top_k" else option] == options[option]


class TestRAGAsync:
    """Tests for RAG async methods."""
    
    def test_aquery(self):
        """Test async query."""
        import asyncio
        from praisonaiagents.rag.pipeline import RAG
        
        mock_knowledge = MagicMock()
        mock_knowledge.search.return_value = [
            {"text": "Async content", "metadata": {}}
        ]
        
        mock_llm = MagicMock()
        mock_llm.get_response.return_value = "Async answer"
        
        rag = RAG(knowledge=mock_knowledge, llm=mock_llm)
        
        async def run_test():
            result = await rag.aquery("Async question")
            return result
        
        result = asyncio.run(run_test())
        assert "Async answer" in result.answer


class TestRAGImports:
    """Tests for RAG module imports."""
    
    def test_lazy_import_rag(self):
        """Test that RAG can be imported from main package."""
        from praisonaiagents import RAG
        assert RAG is not None
    
    def test_lazy_import_rag_config(self):
        """Test that RAGConfig can be imported from main package."""
        from praisonaiagents import RAGConfig
        assert RAGConfig is not None
    
    def test_lazy_import_rag_result(self):
        """Test that RAGResult can be imported from main package."""
        from praisonaiagents import RAGResult
        assert RAGResult is not None
    
    def test_import_from_rag_module(self):
        """Test direct import from rag module."""
        from praisonaiagents.rag import RAG, RAGConfig, RAGResult, Citation
        
        assert RAG is not None
        assert RAGConfig is not None
        assert RAGResult is not None
        assert Citation is not None


@pytest.mark.parametrize("asynchronous", [False, True])
def test_generation_failure_flag_distinguishes_identical_answers(asynchronous):
    import asyncio
    from praisonaiagents.rag.pipeline import RAG

    knowledge, llm = MagicMock(), MagicMock()
    knowledge.search.return_value = [{"text": "evidence", "score": 0.9, "metadata": {"filename": "a.txt"}}]
    rag = RAG(knowledge=knowledge, llm=llm)
    llm.get_response.side_effect = [RuntimeError("offline"), "Error generating response: offline"]

    def ask():
        return asyncio.run(rag.aquery("q")) if asynchronous else rag.query("q")

    failed, recovered = ask(), ask()
    assert failed.answer == recovered.answer == "Error generating response: offline"
    assert failed.metadata["generation_failed"] is True
    assert recovered.metadata["generation_failed"] is False
    assert failed.citations and recovered.citations


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("interface", ["get_response", "chat", "generate", "callable", None])
def test_generation_status_detects_missing_answers_and_preserves_empty_text(asynchronous, interface):
    import asyncio
    from types import SimpleNamespace
    from praisonaiagents.rag.pipeline import RAG

    knowledge = MagicMock()
    knowledge.search.return_value = [{"text": "evidence", "score": 0.9, "metadata": {"filename": "a.txt"}}]
    respond = MagicMock(spec_set=lambda: None, side_effect=[None, ""])
    llm = respond if interface == "callable" else SimpleNamespace()
    if interface not in ("callable", None):
        setattr(llm, interface, respond)
    rag = RAG(knowledge=knowledge, llm=llm)

    def ask():
        return asyncio.run(rag.aquery("q")) if asynchronous else rag.query("q")

    failed = ask()
    assert failed.metadata["generation_failed"] is True
    assert failed.citations
    if interface is None:
        assert failed.answer == str(llm)
        respond.assert_not_called()
    else:
        assert failed.answer == ("None" if interface in ("chat", "get_response") else None)
        empty = ask()
        assert empty.metadata["generation_failed"] is False
        assert empty.answer == ""
        assert empty.citations


def test_retrieve_keeps_identical_passages_from_different_filenames():
    from praisonaiagents.knowledge.models import SearchResultItem
    from praisonaiagents.rag.pipeline import RAG

    store = MagicMock()
    store.search.return_value = [
        SearchResultItem(text="Net 30", filename="a.pdf", score=1.0),
        {"text": "Net 30", "metadata": {"filename": "b.pdf"}, "score": 0.9},
        {"text": "Net 30", "filename": "a.pdf", "score": 0.8},
    ]
    pack = RAG(knowledge=store).retrieve("payment terms", top_k=3)

    assert [c.source for c in pack.citations] == ["a.pdf", "b.pdf"]
    assert [pack.context[a:b] for a, b in pack.metadata["chunk_spans"]] == ["Net 30", "Net 30"]


def test_retrieve_prefers_source_path_over_shared_basename():
    from praisonaiagents.rag.pipeline import RAG

    store = MagicMock()
    store.search.return_value = [
        {"text": "Net 30", "filename": "terms.pdf", "source": path, "score": 1.0}
        for path in ("a/terms.pdf", "b/terms.pdf", "a/terms.pdf")
    ]
    pack = RAG(knowledge=store).retrieve("payment terms", top_k=3)
    assert len(pack.citations) == 2


def test_anonymous_labels_follow_retained_passages_in_context_and_answer():
    from praisonaiagents.rag.pipeline import RAG

    store = MagicMock()
    store.search.return_value = [
        {"text": "", "score": 1.0},
        {"text": "Refund within 30 days", "score": 0.9},
        {"text": "  \n", "score": 0.8},
        {"text": "Keep the receipt", "score": 0.7},
    ]
    model = MagicMock()
    model.get_response.return_value = "Keep the receipt [Source 2]"
    rag = RAG(knowledge=store, llm=model)
    pack = rag.retrieve("refund", top_k=4)
    answer = rag.query("refund", top_k=4)

    expected = "[Source 1]\nRefund within 30 days\n\n---\n\n[Source 2]\nKeep the receipt"
    assert pack.context == answer.context_used == expected
    assert expected in model.get_response.call_args.kwargs["prompt"]
    for result in (pack, answer):
        assert [(c.id, c.source) for c in result.citations] == [("1", "Source 1"), ("2", "Source 2")]
    assert [pack.context[a:b] for a, b in pack.metadata["chunk_spans"]] == [
        "Refund within 30 days", "Keep the receipt",
    ]


@pytest.mark.parametrize("as_dict", [False, True])
def test_retrieval_identifiers_reach_public_citations(as_dict):
    from praisonaiagents.knowledge.retrieval import RetrievalResult
    from praisonaiagents.rag.pipeline import RAG

    hit = RetrievalResult(text="Payment terms", score=0.9, doc_id="contract", chunk_index=0)
    store = MagicMock()
    store.search.return_value = [hit.to_dict() if as_dict else hit]
    pack = RAG(knowledge=store).retrieve("terms")
    citation, = pack.citations
    assert (citation.doc_id, citation.chunk_id) == ("contract", "0")
    assert citation.id == "1"
    assert hit.metadata == {}


def test_citation_id_precedence_and_zero_values():
    from praisonaiagents.rag.pipeline import DefaultCitationFormatter

    hits = [
        {"text": "A", "id": "store", "doc_id": "document", "chunk_index": 3,
         "metadata": {"doc_id": "old", "chunk_id": "part"}},
        {"text": "B", "id": 0, "metadata": {"doc_id": "fallback", "chunk_id": 0}},
        {"text": "C", "metadata": {"doc_id": "meta"}, "doc_id": "top", "chunk_id": "top-part"},
        {"text": "D"},
    ]
    citations = DefaultCitationFormatter().format(hits, start_id=7)
    assert [(c.doc_id, c.chunk_id) for c in citations] == [
        ("store", "part"), ("0", "0"), ("meta", "top-part"), (None, None),
    ]
    assert [c.id for c in citations] == ["7", "8", "9", "10"]
