"""
RAG Pipeline for PraisonAI Agents.

Thin orchestrator that uses Knowledge for retrieval and LLM for generation.
Provides citations, streaming, and async support.
"""

from praisonaiagents._logging import get_logger
from praisonaiagents.errors import BudgetExceededError
import inspect
import re
import time
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from .models import Citation, ContextPack, RAGConfig, RAGResult, RetrievalStrategy
from .context import DefaultContextBuilder, _extract_metadata_value, _extract_value, build_context, deduplicate_chunks, search_knowledge
from .context import _TRUNCATION_MARKER, truncate_context

logger = get_logger(__name__)

# Named options of retrieve() and of a store's search(): never sent to the model
_SEARCH_ONLY_OPTIONS = ("top_k", "limit", "hybrid", "rerank", "filters", "visible_to")

# Options of one model call: never sent to the store
_MODEL_OPTIONS = ("temperature", "max_tokens", "max_completion_tokens", "top_p", "stop", "seed",
                  "presence_penalty", "frequency_penalty", "reasoning_effort")


def _model_options(options: Dict[str, Any]) -> Dict[str, Any]:
    """The options that belong to the model, without those that are None."""
    return {k: options[k] for k in _MODEL_OPTIONS if options.get(k) is not None}


def store_reranks(knowledge: Any) -> bool:
    """Whether the knowledge store uses the reranker model in its configuration.

    mem0 does. The built-in Chroma, SQLite and MongoDB adapters ignore it and say
    so with ``reranks = False``; a store without that attribute is trusted.
    """
    config = getattr(knowledge, "config", None)
    backend = config.get("reranker") if isinstance(config, dict) else None
    if not isinstance(backend, dict) or not backend.get("provider"):
        return False
    if getattr(knowledge, "reranks", None) is False:
        return False
    memory = getattr(knowledge, "memory", None)
    if getattr(memory, "reranks", True) is False:
        return False
    if not hasattr(knowledge, "reranks") and not hasattr(memory, "reranks"):
        logger.debug(
            "Trusting store %s to apply configured reranker (no 'reranks' attribute)",
            type(knowledge).__name__,
        )
    return True


def _accepted(function, options):
    """The ``options`` that ``function`` takes, so a plain function as the model is not given others."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return options
    if any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters):
        return options
    names = {parameter.name for parameter in parameters}
    left_out = sorted(set(options) - names)
    if left_out:
        logger.warning("The model function takes no %s: left out", ", ".join(left_out))
    return {name: value for name, value in options.items() if name in names}


class DefaultCitationFormatter:
    """
    Default implementation of CitationFormatterProtocol.
    
    Creates Citation objects from search results with stable IDs.
    """
    
    def format(
        self,
        results: List[Dict[str, Any]],
        start_id: int = 1,
    ) -> List[Citation]:
        """Format retrieval results as citations."""
        citations = []
        
        for i, result in enumerate(results):
            # Handle both dict and dataclass formats
            is_dict = isinstance(result, dict)
            
            # Extract text field
            if is_dict:
                text = result.get("text") or result.get("memory", "")
            else:
                text = getattr(result, "text", None) or getattr(result, "memory", None) or ""
                
            # CRITICAL: Handle metadata=None - ensure always dict
            if is_dict:
                metadata = result.get("metadata") or {}
            else:
                metadata = getattr(result, "metadata", None)
                if metadata is None:
                    metadata = {}
                    
            score = result.get("score", 0.0) if is_dict else getattr(result, "score", 0.0)
            
            # Match build_context for stores that return top-level provenance.
            source = _extract_metadata_value(result, metadata, "source")
            filename = _extract_metadata_value(result, metadata, "filename")
            
            # Keep store IDs first, then recover RetrievalResult provenance.
            # A zero index identifies the first passage.
            doc_id = _extract_value(result, "id")
            if doc_id in (None, ""):
                doc_id = _extract_metadata_value(result, metadata, "doc_id")
            chunk_id = _extract_metadata_value(result, metadata, "chunk_id")
            if chunk_id in (None, ""):
                chunk_id = _extract_metadata_value(result, metadata, "chunk_index")
            
            citation = Citation(
                id=str(start_id + i),
                source=filename or source or f"Source {start_id + i}",
                text=text[:500] if text else "",  # Limit snippet length
                score=float(score) if score else 0.0,
                doc_id=str(doc_id) if doc_id not in (None, "") else None,
                chunk_id=str(chunk_id) if chunk_id not in (None, "") else None,
                metadata=metadata,
            )
            citations.append(citation)
        
        return citations

class RAG:
    """
    Retrieval Augmented Generation Pipeline.
    
    Thin orchestrator that:
    1. Retrieves relevant context from Knowledge
    2. Optionally reranks results
    3. Builds context with token-aware truncation
    4. Generates answer using LLM
    5. Returns answer with citations
    
    Usage:
        from praisonaiagents.rag import RAG
        from praisonaiagents.knowledge import Knowledge
        
        knowledge = Knowledge(config={...})
        knowledge.add("document.pdf")
        
        rag = RAG(knowledge=knowledge)
        result = rag.query("What is the main finding?")
        print(result.answer)
        for citation in result.citations:
            print(f"  [{citation.id}] {citation.source}")
    """
    
    def __init__(
        self,
        knowledge: Any,
        llm: Optional[Any] = None,
        config: Optional[RAGConfig] = None,
        reranker: Optional[Any] = None,
        context_builder: Optional[Any] = None,
        citation_formatter: Optional[Any] = None,
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            knowledge: Knowledge instance for retrieval
            llm: Optional LLM instance (uses default if not provided)
            config: RAG configuration
            reranker: Optional reranker for result refinement
            context_builder: Optional custom context builder
            citation_formatter: Optional custom citation formatter
        """
        self.knowledge = knowledge
        self._llm = llm
        self.config = config or RAGConfig()
        self.reranker = reranker
        self.context_builder = context_builder or DefaultContextBuilder()
        self.citation_formatter = citation_formatter or DefaultCitationFormatter()
        
        # Lazy LLM initialization
        self._llm_initialized = False
    
    @property
    def llm(self):
        """Lazy load LLM if not provided."""
        if self._llm is not None:
            return self._llm
        
        if not self._llm_initialized:
            try:
                from praisonaiagents.llm import LLM
                from praisonaiagents.llm.model_providers import DEFAULT_MODEL
                # Use default model from config or fallback to DEFAULT_MODEL
                model = self.config.model if self.config.model else DEFAULT_MODEL
                self._llm = LLM(model=model)
                self._llm_initialized = True
            except ImportError:
                logger.warning("LLM not available, using simple completion")
                self._llm = None
                self._llm_initialized = True
        
        return self._llm
    
    def _retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None,
        hybrid: Optional[bool] = None,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant chunks from Knowledge.
        
        Args:
            query: Search query
            user_id: Optional user ID for scoping
            agent_id: Optional agent ID for scoping
            run_id: Optional run ID for scoping
            
        Returns:
            List of search results
        """
        # top_k is per call and never written back to the shared config
        want = self.config.top_k if top_k is None else top_k
        return search_knowledge(
            self.knowledge,
            query,
            # Fetch a wider pool when it is reordered; _search cuts it to top_k.
            top_k=want * 4 if hybrid or self._reranked(rerank) else want,
            min_score=self.config.min_score,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            rerank=rerank,
            hybrid=hybrid,
            **kwargs,
        )
    
    def _search(
        self,
        query: str,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None,
        hybrid: Optional[bool] = None,
        temperature: Optional[float] = None,  # for the model, so not sent to the store
        **kwargs,
    ) -> List[Any]:
        """Retrieve, then rerank; the options apply to this call only."""
        kwargs = {k: v for k, v in kwargs.items() if k not in _MODEL_OPTIONS}
        if hybrid is None and self._strategy_name(None) == RetrievalStrategy.HYBRID.value:
            hybrid = True
        results = self._retrieve(query=query, top_k=top_k, rerank=rerank, hybrid=hybrid, **kwargs)
        if hybrid:
            # Copies would take the places of other passages in the cut below.
            results = self._fuse_keyword_ranks(query, deduplicate_chunks(results))
        elif len(results) > (self.config.top_k if top_k is None else top_k):
            results = deduplicate_chunks(results)  # a wider pool: copies must not use up top_k
        results = self._rerank(query, results, rerank=rerank)
        return results[:self.config.top_k if top_k is None else top_k]
    
    def _strategy_name(self, hybrid: Optional[bool]) -> str:
        """The strategy of one call, given the caller's ``hybrid`` (``None`` if omitted)."""
        strategy = self.config.retrieval_strategy
        strategy = getattr(strategy, "value", strategy)  # a plain string is accepted too
        if hybrid:
            return RetrievalStrategy.HYBRID.value
        if hybrid is not None and strategy == RetrievalStrategy.HYBRID.value:
            return RetrievalStrategy.BASIC.value
        return strategy

    @staticmethod
    def _fuse_keyword_ranks(query: str, results: List[Any]) -> List[Any]:
        """Order ``results`` by the store's rank and their BM25 rank together."""
        from ..knowledge.index import KeywordIndex
        from ..knowledge.retrieval import RetrievalResult, reciprocal_rank_fusion

        index = KeywordIndex()
        texts = [str(_extract_value(r, "text") or _extract_value(r, "memory") or "") for r in results]
        ids = index.add_documents(texts, ids=[str(i) for i in range(len(texts))])
        by_keyword = [hit["id"] for hit in index.query(query, top_k=len(ids)) if hit["score"] > 0]
        fused = reciprocal_rank_fusion([
            [RetrievalResult(text="", score=0.0, doc_id=i) for i in ranking] for ranking in (ids, by_keyword)
        ])
        return [results[int(hit.doc_id)] for hit in fused]

    def _reranked(self, rerank: Optional[bool]) -> bool:
        """Whether a reranker runs for the caller's ``rerank`` (``None`` if
        omitted): the local one, or a backend reranker configured on the
        knowledge (e.g. mem0 with rerank_model), which has its own default."""
        if self.reranker and (self.config.rerank if rerank is None else rerank):
            return True
        if not store_reranks(self.knowledge):
            return False
        backend = self.knowledge.config["reranker"]
        return bool(backend.get("default_rerank") if rerank is None else rerank)

    def _rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        rerank: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """
        Rerank results if reranker is configured.
        
        Args:
            query: Original query
            results: Results to rerank
            
        Returns:
            Reranked results
        """
        if rerank is None:
            rerank = self.config.rerank
        if not rerank or not self.reranker:
            return results
        
        try:
            reranked = self.reranker.rerank(
                query=query,
                results=results,
                top_k=self.config.rerank_top_k,
            )
            return reranked
        except Exception as e:
            logger.warning(f"Reranking failed: {e}, using original order")
            return results
    
    def _build_context(
        self,
        results: List[Dict[str, Any]],
        *,
        spans: Optional[list] = None,
    ) -> tuple:
        """
        Build context from results.
        
        Returns:
            Tuple of (context_string, used_results)
        """
        return build_context(
            results=results,
            max_tokens=self.config.max_context_tokens,
            deduplicate=True,
            spans=spans,
        )
    
    def _format_citations(
        self,
        results: List[Dict[str, Any]],
    ) -> List[Citation]:
        """Format results as citations."""
        if not self.config.include_citations:
            return []
        
        return self.citation_formatter.format(results)
    
    def _generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        *,
        _metadata: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> str:
        """
        Generate answer using LLM.
        
        Args:
            prompt: Full prompt with context
            system_prompt: Optional system prompt
            
        Returns:
            Generated answer
        """
        if _metadata is not None:
            _metadata["generation_failed"] = self.llm is None
        if self.llm is None:
            return "LLM not available. Please configure an LLM."
        
        coerce_answer = True
        try:
            # Try different LLM interfaces
            if hasattr(self.llm, 'get_response'):
                # PraisonAI LLM interface - prompt can be string or messages list
                if system_prompt:
                    response = self.llm.get_response(
                        prompt=prompt,
                        system_prompt=system_prompt,
                        verbose=False,
                        stream=False,
                        **kwargs
                    )
                else:
                    response = self.llm.get_response(
                        prompt=prompt,
                        verbose=False,
                        stream=False,
                        **kwargs
                    )
            elif hasattr(self.llm, 'chat'):
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.llm.chat(messages=messages, **kwargs)
            elif hasattr(self.llm, 'generate'):
                response = self.llm.generate(prompt, **_accepted(self.llm.generate, kwargs))
                coerce_answer = False
            elif callable(self.llm):
                response = self.llm(prompt, **_accepted(self.llm, kwargs))
                coerce_answer = False
            else:
                if _metadata is not None:
                    _metadata["generation_failed"] = True
                return str(self.llm)

            if _metadata is not None:
                _metadata["generation_failed"] = response is None
            if coerce_answer and not isinstance(response, str):
                return str(response)
            return response
        except (BudgetExceededError, InterruptedError):
            raise  # A stopped agent is not an answer
        except Exception as e:
            if _metadata is not None:
                _metadata["generation_failed"] = True
            logger.error(f"LLM generation failed: {e}")
            return f"Error generating response: {e}"
    
    def _build_prompt(
        self,
        question: str,
        context: str,
    ) -> str:
        """Build prompt from template."""
        return self.config.template.format(
            question=question,
            context=context,
        )
    
    def retrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        hybrid: Optional[bool] = None,
        rerank: Optional[bool] = None,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> ContextPack:
        """
        Retrieve context without LLM generation (Orchestrator pattern).
        
        Returns a ContextPack that can be passed to Agent.chat_with_context().
        This enables conditional retrieval - only retrieve when needed.
        
        Args:
            query: Search query
            top_k: Override config top_k
            hybrid: Override config hybrid retrieval: a wider pool from the store,
                ordered by its own rank and a BM25 keyword rank together
            rerank: Override config rerank
            filters: Optional metadata filters
            user_id: Optional user ID for scoping
            agent_id: Optional agent ID for scoping
            run_id: Optional run ID for scoping
            
        Returns:
            ContextPack with context string and citations (no LLM call)
        """
        return self._retrieve_pack(
            None,
            query=query,
            top_k=top_k,
            hybrid=hybrid,
            rerank=rerank,
            filters=filters,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )

    def _retrieve_pack(
        self,
        context_budget: Optional[int],
        /,
        query: str,
        *,
        top_k: Optional[int] = None,
        hybrid: Optional[bool] = None,
        rerank: Optional[bool] = None,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> ContextPack:
        """Build a context pack, optionally fitting its budget before formatting citations."""
        start_time = time.time()
        
        # Resolve per-call overrides without mutating the shared config:
        # aretrieve() runs this in an executor, so concurrent calls on one RAG
        # would otherwise see (and permanently "restore") each other's values.
        eff_top_k = self.config.top_k if top_k is None else top_k
        
        # 1-2. Retrieve, then rerank (optional)
        results = self._search(
            query=query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters=filters,
            top_k=eff_top_k,
            rerank=rerank,
            # False is the default: the store hears of it only when the config says otherwise.
            hybrid=None if self._strategy_name(None) == self._strategy_name(hybrid) else hybrid,
            **kwargs,
        )
        
        # 3. Build context
        build_context_for_results = self._build_context
        spans: Optional[list] = None
        if getattr(build_context_for_results, "__func__", None) is __class__._build_context:
            spans = []
            context, used_results = build_context_for_results(results, spans=spans)
            if context_budget is not None:
                trimmed = truncate_context(context, context_budget)
                if trimmed != context:
                    retained = len(trimmed.removesuffix(_TRUNCATION_MARKER))
                    kept_entries = [
                        (result, (start, min(end, retained)))
                        for result, (start, end) in zip(used_results, spans)
                        if start < retained and context[start:min(end, retained)].strip()
                    ]
                    used_results = [result for result, _ in kept_entries]
                    spans = [span for _, span in kept_entries]
                    context = trimmed[:spans[-1][1]] + trimmed[retained:] if spans else ""
        else:
            context, used_results = build_context_for_results(results)
        
        # 4. Format citations
        citations = (
            [] if context_budget is not None and not used_results
            else self._format_citations(used_results)
        )
        
        elapsed = time.time() - start_time
        
        metadata = {
            "elapsed_seconds": elapsed,
            "num_results": len(results),
            "num_citations": len(citations),
            "retrieval_strategy": self._strategy_name(hybrid),
            "reranked": self._reranked(rerank),
            "top_k": eff_top_k,
        }
        if (
            spans
            and len(citations) == len(spans)
            and getattr(self._format_citations, "__func__", None) is __class__._format_citations
            and isinstance(self.citation_formatter, DefaultCitationFormatter)
            and getattr(self.citation_formatter.format, "__func__", None) is DefaultCitationFormatter.format
        ):
            metadata["chunk_spans"] = spans
        return ContextPack(context=context, citations=citations, query=query, metadata=metadata)

    def _retrieve_with_budget(self, budget: int, /, **options) -> ContextPack:
        """Apply an AutoRag budget early when retrieval uses the native builder."""
        # Compare with this method's defining class so another import of the
        # module cannot hide an existing instance's native methods.
        if (
            getattr(self.retrieve, "__func__", None) is __class__.retrieve
            and getattr(self._build_context, "__func__", None) is __class__._build_context
        ):
            return self._retrieve_pack(budget, **options)
        return self.retrieve(**options)
    
    async def aretrieve(
        self,
        query: str,
        *,
        top_k: Optional[int] = None,
        hybrid: Optional[bool] = None,
        rerank: Optional[bool] = None,
        filters: Optional[Dict[str, Any]] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> ContextPack:
        """
        Async version of retrieve.
        
        Currently wraps sync version. Can be extended for true async.
        """
        import asyncio
        # asyncio.to_thread copies contextvars into the worker thread
        return await asyncio.to_thread(
            self.retrieve,
            query=query,
            top_k=top_k,
            hybrid=hybrid,
            rerank=rerank,
            filters=filters,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
    
    def query(
        self,
        question: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> RAGResult:
        """
        Execute RAG query.
        
        Args:
            question: User's question
            user_id: Optional user ID for scoping
            agent_id: Optional agent ID for scoping
            run_id: Optional run ID for scoping
            **kwargs: ``temperature`` goes to the model, the rest to the search
            
        Returns:
            RAGResult with answer and citations. Metadata key generation_failed
            indicates a missing or unsupported LLM, an exception, or a None
            response. An empty string is a generated answer.
        """
        start_time = time.time()
        
        # 1-2. Retrieve, then rerank (optional)
        results = self._search(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Generate answer
        prompt = self._build_prompt(question, context)
        generation_metadata = {}
        answer = self._generate(
            _metadata=generation_metadata,
            prompt=prompt,
            system_prompt=self.config.system_prompt,
            **_model_options(kwargs),
        )
        
        # 5. Format citations
        citations = self._format_citations(used_results)
        
        # Build result
        elapsed = time.time() - start_time
        
        return RAGResult(
            answer=answer,
            citations=citations,
            context_used=context,
            query=question,
            metadata={
                **generation_metadata,
                "elapsed_seconds": elapsed,
                "num_results": len(results),
                "num_citations": len(citations),
                "retrieval_strategy": self._strategy_name(kwargs.get("hybrid")),
                "reranked": self._reranked(kwargs.get("rerank")),
            },
        )
    
    async def aquery(
        self,
        question: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> RAGResult:
        """
        Async version of query.
        
        Currently wraps sync version. Can be extended for true async.
        """
        import asyncio
        # asyncio.to_thread copies contextvars into the worker thread
        return await asyncio.to_thread(
            self.query,
            question=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
    
    def stream(
        self,
        question: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> Iterator[str]:
        """
        Stream RAG response.
        
        Yields tokens as they are generated.
        Final yield includes citation metadata.
        
        Args:
            question: User's question
            user_id: Optional user ID
            agent_id: Optional agent ID
            run_id: Optional run ID
            
        Yields:
            Response tokens
        """
        # 1-2. Retrieve, then rerank (optional)
        results = self._search(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
        for option in _SEARCH_ONLY_OPTIONS:
            kwargs.pop(option, None)
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Build prompt
        prompt = self._build_prompt(question, context)
        
        # 5. Stream generation
        yield from self._stream_generate(prompt, **kwargs)
    
    def _stream_generate(self, prompt: str, **kwargs) -> Iterator[str]:
        """Synchronously stream the LLM answer for an already-built prompt."""
        if self.llm is None:
            yield "LLM not available."
            return
        
        try:
            # Try streaming interface
            if hasattr(self.llm, 'stream'):
                messages = []
                if self.config.system_prompt:
                    messages.append({"role": "system", "content": self.config.system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                for chunk in self.llm.stream(messages=messages, **kwargs):
                    yield chunk
            else:
                # Fallback to non-streaming
                answer = self._generate(prompt, self.config.system_prompt, **_model_options(kwargs))
                # Simulate streaming while preserving newlines and indentation
                for token in re.findall(r'\S+\s*|\s+', str(answer)):
                    yield token
        except (BudgetExceededError, InterruptedError):
            raise
        except Exception as e:
            logger.error(f"Streaming failed: {e}")
            yield f"Error: {e}"
    
    async def astream(
        self,
        question: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> AsyncIterator[str]:
        """
        Async streaming RAG response.
        
        Yields tokens as they are generated. Blocking retrieval, reranking
        and sync LLM streaming run in worker threads so the event loop
        stays responsive.
        """
        import asyncio
        
        # 1-2. Retrieve, then rerank (embedding + vector search are blocking)
        results = await asyncio.to_thread(
            self._search,
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
        for option in _SEARCH_ONLY_OPTIONS:
            kwargs.pop(option, None)
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Build prompt
        prompt = self._build_prompt(question, context)
        
        # 5. Stream generation
        if self.llm is None:
            yield "LLM not available."
            return
        
        try:
            # Try async streaming interface
            if hasattr(self.llm, 'astream'):
                messages = []
                if self.config.system_prompt:
                    messages.append({"role": "system", "content": self.config.system_prompt})
                messages.append({"role": "user", "content": prompt})
                
                async for chunk in self.llm.astream(messages=messages, **kwargs):
                    yield chunk
            else:
                # Fallback: pump the sync generator from a worker thread
                # (reuses the context already retrieved above)
                it = self._stream_generate(prompt, **kwargs)
                sentinel = object()
                while True:
                    chunk = await asyncio.to_thread(next, it, sentinel)
                    if chunk is sentinel:
                        break
                    yield chunk
        except (BudgetExceededError, InterruptedError):
            raise
        except Exception as e:
            logger.error(f"Async streaming failed: {e}")
            yield f"Error: {e}"
    
    def get_citations(
        self,
        question: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        **kwargs,
    ) -> List[Citation]:
        """
        Get citations without generating answer.
        
        Useful for retrieval-only workflows.
        """
        results = self._search(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **kwargs,
        )
        return self._format_citations(results)
