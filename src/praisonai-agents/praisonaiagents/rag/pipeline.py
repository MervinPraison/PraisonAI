"""
RAG Pipeline for PraisonAI Agents.

Thin orchestrator that uses Knowledge for retrieval and LLM for generation.
Provides citations, streaming, and async support.
"""

from praisonaiagents._logging import get_logger
import re
import time
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional

from .models import Citation, ContextPack, RAGConfig, RAGResult
from .context import build_context, DefaultContextBuilder

logger = get_logger(__name__)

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
            
            # Extract source info
            source = metadata.get("source", "")
            filename = metadata.get("filename", "")
            
            if is_dict:
                doc_id = result.get("id") or metadata.get("doc_id", "")
            else:
                doc_id = getattr(result, "id", None) or metadata.get("doc_id", "")
                
            chunk_id = metadata.get("chunk_id", "")
            
            citation = Citation(
                id=str(start_id + i),
                source=filename or source or f"Source {start_id + i}",
                text=text[:500] if text else "",  # Limit snippet length
                score=float(score) if score else 0.0,
                doc_id=str(doc_id) if doc_id else None,
                chunk_id=str(chunk_id) if chunk_id else None,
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

    def _resolve_retrieval_overrides(
        self, kwargs: Optional[Dict[str, Any]] = None
    ) -> tuple:
        """Split ``top_k``/``rerank`` out of ``kwargs`` (avoid duplicate args)."""
        kw = dict(kwargs or {})
        top_k = kw.pop("top_k", None)
        rerank = kw.pop("rerank", None)
        eff_top_k = self.config.top_k if top_k is None else top_k
        eff_rerank = self.config.rerank if rerank is None else rerank
        return eff_top_k, eff_rerank, kw

    def _backend_rerank_configured(self) -> bool:
        cfg = getattr(self.knowledge, "config", None)
        backend = cfg.get("reranker") if isinstance(cfg, dict) else None
        return bool(isinstance(backend, dict) and backend.get("provider"))

    def _search_limit(self, want: int, rerank: Optional[bool]) -> Optional[int]:
        """``limit`` for ``Knowledge.search`` — ``None`` = store/backend default."""
        use_rerank = self.config.rerank if rerank is None else rerank
        if not use_rerank:
            return want
        if self.reranker:
            return want * 4
        if self._backend_rerank_configured():
            return None
        return want

    def _retrieve(
        self,
        query: str,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
        top_k: Optional[int] = None,
        rerank: Optional[bool] = None,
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
        search_kwargs = dict(kwargs)
        if top_k is None and "top_k" in search_kwargs:
            top_k = search_kwargs.pop("top_k")
        else:
            search_kwargs.pop("top_k", None)
        if rerank is None and "rerank" in search_kwargs:
            rerank = search_kwargs.pop("rerank")
        else:
            search_kwargs.pop("rerank", None)

        want = self.config.top_k if top_k is None else top_k
        candidates = self._search_limit(want, rerank)
        if candidates is not None and search_kwargs.get("limit") is None:
            search_kwargs["limit"] = candidates

        search_call = dict(
            query=query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            **search_kwargs,
        )
        if rerank is not None:
            search_call["rerank"] = rerank

        results = self.knowledge.search(**search_call)
        
        # Handle different result formats
        if isinstance(results, dict):
            results = results.get("results", [])
        elif hasattr(results, "results") and isinstance(getattr(results, "results"), list):
            results = getattr(results, "results")
            
        # Filter by minimum score
        if self.config.min_score > 0:
            filtered = []
            for r in results:
                # Handle both dict and dataclass/pydantic models
                score = r.get("score", 0) if isinstance(r, dict) else getattr(r, "score", 0)
                if score >= self.config.min_score:
                    filtered.append(r)
            results = filtered
        
        pool = candidates if candidates is not None else len(results)
        return results[:pool]
    
    def _reranked(self, rerank: bool) -> bool:
        """Whether a reranker actually ran: the local one, or a backend
        reranker configured on the knowledge (e.g. mem0 with rerank_model)."""
        if not rerank:
            return False
        if self.reranker:
            return True
        cfg = getattr(self.knowledge, "config", None)
        backend = cfg.get("reranker") if isinstance(cfg, dict) else None
        return bool(isinstance(backend, dict) and backend.get("default_rerank") and backend.get("provider"))

    def _rerank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        rerank: Optional[bool] = None,
        top_k: Optional[int] = None,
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
        want = self.config.top_k if top_k is None else top_k
        if not rerank or not self.reranker:
            return results[:want]

        rerank_cap = self.config.rerank_top_k or want
        try:
            reranked = self.reranker.rerank(
                query=query,
                results=results,
                top_k=rerank_cap,
            )
            return reranked[:want]
        except Exception as e:
            logger.warning(f"Reranking failed: {e}, using original order")
            return results[:want]
    
    def _build_context(
        self,
        results: List[Dict[str, Any]],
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
        if self.llm is None:
            return "LLM not available. Please configure an LLM."
        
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
                return response if isinstance(response, str) else str(response)
            elif hasattr(self.llm, 'chat'):
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})
                response = self.llm.chat(messages=messages, **kwargs)
                return response if isinstance(response, str) else str(response)
            elif hasattr(self.llm, 'generate'):
                return self.llm.generate(prompt, **kwargs)
            elif callable(self.llm):
                return self.llm(prompt, **kwargs)
            else:
                return str(self.llm)
        except Exception as e:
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
            hybrid: Override config hybrid retrieval
            rerank: Override config rerank
            filters: Optional metadata filters
            user_id: Optional user ID for scoping
            agent_id: Optional agent ID for scoping
            run_id: Optional run ID for scoping
            
        Returns:
            ContextPack with context string and citations (no LLM call)
        """
        start_time = time.time()
        
        # Resolve per-call overrides without mutating the shared config:
        # aretrieve() runs this in an executor, so concurrent calls on one RAG
        # would otherwise see (and permanently "restore") each other's values.
        eff_top_k = self.config.top_k if top_k is None else top_k
        eff_rerank = self.config.rerank if rerank is None else rerank
        
        extra = dict(kwargs)
        extra.pop("top_k", None)
        extra.pop("rerank", None)

        # 1. Retrieve
        results = self._retrieve(
            query=query,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            filters=filters,
            top_k=eff_top_k,
            rerank=eff_rerank,
            **extra,
        )
        
        # 2. Rerank (optional)
        results = self._rerank(query, results, rerank=eff_rerank, top_k=eff_top_k)
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Format citations
        citations = self._format_citations(used_results)
        
        elapsed = time.time() - start_time
        
        return ContextPack(
            context=context,
            citations=citations,
            query=query,
            metadata={
                "elapsed_seconds": elapsed,
                "num_results": len(results),
                "num_citations": len(citations),
                "retrieval_strategy": self.config.retrieval_strategy.value,
                "reranked": self._reranked(eff_rerank),
                "top_k": eff_top_k,
            },
        )
    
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
            
        Returns:
            RAGResult with answer and citations
        """
        start_time = time.time()
        eff_top_k, eff_rerank, llm_kwargs = self._resolve_retrieval_overrides(kwargs)

        # 1. Retrieve
        results = self._retrieve(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            top_k=eff_top_k,
            rerank=eff_rerank,
            **llm_kwargs,
        )
        
        # 2. Rerank (optional)
        results = self._rerank(question, results, rerank=eff_rerank, top_k=eff_top_k)
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Generate answer
        prompt = self._build_prompt(question, context)
        answer = self._generate(
            prompt=prompt,
            system_prompt=self.config.system_prompt,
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
                "elapsed_seconds": elapsed,
                "num_results": len(results),
                "num_citations": len(citations),
                "retrieval_strategy": self.config.retrieval_strategy.value,
                "reranked": self._reranked(self.config.rerank),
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
        eff_top_k, eff_rerank, llm_kwargs = self._resolve_retrieval_overrides(kwargs)

        # 1. Retrieve
        results = self._retrieve(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            top_k=eff_top_k,
            rerank=eff_rerank,
            **llm_kwargs,
        )
        
        # 2. Rerank
        results = self._rerank(question, results, rerank=eff_rerank, top_k=eff_top_k)
        
        # 3. Build context
        context, used_results = self._build_context(results)
        
        # 4. Build prompt
        prompt = self._build_prompt(question, context)
        
        # 5. Stream generation
        yield from self._stream_generate(prompt, **llm_kwargs)
    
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
                answer = self._generate(prompt, self.config.system_prompt)
                # Simulate streaming while preserving newlines and indentation
                for token in re.findall(r'\S+\s*|\s+', str(answer)):
                    yield token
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

        eff_top_k, eff_rerank, llm_kwargs = self._resolve_retrieval_overrides(kwargs)

        def _retrieve_rerank():
            rows = self._retrieve(
                query=question,
                user_id=user_id,
                agent_id=agent_id,
                run_id=run_id,
                top_k=eff_top_k,
                rerank=eff_rerank,
                **llm_kwargs,
            )
            return self._rerank(
                question, rows, rerank=eff_rerank, top_k=eff_top_k
            )

        results = await asyncio.to_thread(_retrieve_rerank)
        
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
                
                async for chunk in self.llm.astream(messages=messages, **llm_kwargs):
                    yield chunk
            else:
                # Fallback: pump the sync generator from a worker thread
                # (reuses the context already retrieved above)
                it = self._stream_generate(prompt, **llm_kwargs)
                sentinel = object()
                while True:
                    chunk = await asyncio.to_thread(next, it, sentinel)
                    if chunk is sentinel:
                        break
                    yield chunk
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
        eff_top_k, eff_rerank, search_kwargs = self._resolve_retrieval_overrides(kwargs)

        results = self._retrieve(
            query=question,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            top_k=eff_top_k,
            rerank=eff_rerank,
            **search_kwargs,
        )
        results = self._rerank(question, results, rerank=eff_rerank, top_k=eff_top_k)
        return self._format_citations(results)
