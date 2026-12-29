"""
Retriever Implementations for PraisonAI.

Provides concrete implementations of RetrieverProtocol:
- BasicRetriever: Simple vector similarity retrieval
- FusionRetriever: Multi-query with RRF fusion
- RecursiveRetriever: Depth-limited sub-retrieval
- AutoMergeRetriever: Merges adjacent chunks
"""

import asyncio
import logging
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def _to_result(hit: Any, **fields: Any) -> Any:
    """Convert a vector store hit to a RetrievalResult; ``fields`` are set on top."""
    from praisonaiagents.knowledge.retrieval import RetrievalResult
    
    return RetrievalResult(**{
        "text": hit.text if hasattr(hit, 'text') else str(hit),
        "score": hit.score if hasattr(hit, 'score') else 1.0,
        "metadata": hit.metadata if hasattr(hit, 'metadata') else {},
        "doc_id": hit.id if hasattr(hit, 'id') else None,
        **fields,
    })


class _ThreadedRetriever:
    """Async retrieval for retrievers that have a blocking ``retrieve``."""
    
    async def aretrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """Async retrieval — never blocks the caller's event loop.

        The underlying retrieve() makes synchronous blocking calls
        (embedding + vector-store query), so it is handed to
        asyncio.to_thread rather than run on the loop thread. Providers
        with a native async API should override this to await it directly.
        """
        return await asyncio.to_thread(
            self.retrieve, query, top_k, filter, **kwargs
        )


class BasicRetriever(_ThreadedRetriever):
    """
    Basic vector similarity retriever.
    
    Simply queries the vector store and returns results.
    """
    
    name: str = "basic"
    
    def __init__(
        self,
        vector_store: Any,
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
        top_k: int = 10,
        **kwargs
    ):
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self.top_k = top_k
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """Retrieve documents by vector similarity."""
        k = top_k or self.top_k
        
        # Get query embedding
        if self.embedding_fn:
            query_embedding = self.embedding_fn(query)
        else:
            raise ValueError("embedding_fn is required for BasicRetriever")
        
        # Query vector store
        results = self.vector_store.query(
            embedding=query_embedding,
            top_k=k,
            filter=filter
        )
        
        return [
            _to_result(r, chunk_index=r.metadata.get('chunk_index') if hasattr(r, 'metadata') else None)
            for r in results
        ]


class FusionRetriever(_ThreadedRetriever):
    """
    Fusion retriever using Reciprocal Rank Fusion.
    
    Generates multiple query variations and fuses results.
    """
    
    name: str = "fusion"
    
    def __init__(
        self,
        vector_store: Any,
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
        llm: Optional[Any] = None,
        num_queries: int = 3,
        top_k: int = 10,
        rrf_k: int = 60,
        **kwargs
    ):
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self.llm = llm
        self.num_queries = num_queries
        self.top_k = top_k
        self.rrf_k = rrf_k
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """Retrieve with query fusion."""
        from praisonaiagents.knowledge.retrieval import reciprocal_rank_fusion
        
        k = top_k or self.top_k
        
        # Generate query variations
        queries = self._generate_query_variations(query)
        
        # Retrieve for each query
        all_results = []
        for q in queries:
            if self.embedding_fn:
                q_embedding = self.embedding_fn(q)
                results = self.vector_store.query(
                    embedding=q_embedding,
                    top_k=k,
                    filter=filter
                )
                all_results.append([_to_result(r) for r in results])
        
        # Fuse results using RRF
        fused = reciprocal_rank_fusion(all_results, k=self.rrf_k)
        
        return fused[:k]
    
    def _generate_query_variations(self, query: str) -> List[str]:
        """Generate query variations."""
        queries = [query]
        
        # Try LLM-based variation if available
        if self.llm and len(queries) < self.num_queries:
            try:
                prompt = f"""Generate {self.num_queries - 1} alternative phrasings of this search query.
Return only the queries, one per line.

Original query: {query}"""
                response = self.llm.chat(prompt)
                if response:
                    for line in response.strip().split("\n"):
                        line = line.strip()
                        if line and line != query:
                            queries.append(line)
                            if len(queries) >= self.num_queries:
                                break
            except Exception as e:
                logger.warning(f"LLM query variation failed: {e}")
        
        # Fallback: simple variations
        if len(queries) < self.num_queries:
            # Add question form
            if not query.endswith("?"):
                queries.append(f"What is {query}?")
            # Add keyword form
            keywords = " ".join(query.split()[:5])
            if keywords != query:
                queries.append(keywords)
        
        return queries[:self.num_queries]


class RecursiveRetriever(_ThreadedRetriever):
    """
    Recursive retriever with depth-limited sub-retrieval.
    
    Retrieves, expands queries based on results, and retrieves again.
    """
    
    name: str = "recursive"
    
    def __init__(
        self,
        vector_store: Any,
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
        llm: Optional[Any] = None,
        max_depth: int = 2,
        top_k: int = 10,
        **kwargs
    ):
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self.llm = llm
        self.max_depth = max_depth
        self.top_k = top_k
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """Retrieve with recursive expansion."""
        k = top_k or self.top_k
        seen_ids = set()
        all_results = []
        
        current_queries = [query]
        
        for depth in range(self.max_depth):
            next_queries = []
            
            for q in current_queries:
                if self.embedding_fn:
                    q_embedding = self.embedding_fn(q)
                    results = self.vector_store.query(
                        embedding=q_embedding,
                        top_k=k,
                        filter=filter
                    )
                    
                    for r in results:
                        r_id = r.id if hasattr(r, 'id') else r.text[:50]
                        if r_id not in seen_ids:
                            seen_ids.add(r_id)
                            all_results.append(_to_result(r))
                            
                            # Generate follow-up query from result
                            if depth < self.max_depth - 1 and self.llm:
                                follow_up = self._generate_follow_up(query, r.text if hasattr(r, 'text') else str(r))
                                if follow_up:
                                    next_queries.append(follow_up)
            
            current_queries = next_queries[:3]  # Limit expansion
            if not current_queries:
                break
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        return all_results[:k]
    
    def _generate_follow_up(self, original_query: str, context: str) -> Optional[str]:
        """Generate a follow-up query based on retrieved context."""
        if not self.llm:
            return None
        
        try:
            prompt = f"""Based on this search result, generate a follow-up query to find more relevant information.
Return only the query, nothing else.

Original query: {original_query}
Search result: {context[:500]}"""
            response = self.llm.chat(prompt)
            if response:
                return response.strip()
        except Exception as e:
            logger.warning(f"Follow-up query generation failed: {e}")
        
        return None


class AutoMergeRetriever(_ThreadedRetriever):
    """
    Auto-merge retriever that combines adjacent chunks.
    
    Retrieves chunks and merges those from the same document.
    """
    
    name: str = "auto_merge"
    
    def __init__(
        self,
        vector_store: Any,
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
        top_k: int = 10,
        max_gap: int = 1,
        **kwargs
    ):
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self.top_k = top_k
        self.max_gap = max_gap
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """Retrieve and merge adjacent chunks."""
        from praisonaiagents.knowledge.retrieval import merge_adjacent_chunks
        
        k = top_k or self.top_k
        
        # Get more results than needed for merging
        fetch_k = k * 3
        
        if self.embedding_fn:
            q_embedding = self.embedding_fn(query)
            results = self.vector_store.query(
                embedding=q_embedding,
                top_k=fetch_k,
                filter=filter
            )
            
            retrieval_results = [
                _to_result(
                    r,
                    doc_id=r.metadata.get('doc_id') if hasattr(r, 'metadata') else None,
                    chunk_index=r.metadata.get('chunk_index') if hasattr(r, 'metadata') else None,
                )
                for r in results
            ]
            
            # Merge adjacent chunks
            merged = merge_adjacent_chunks(retrieval_results, max_gap=self.max_gap)
            return merged[:k]
        
        return []


class HybridRetriever(_ThreadedRetriever):
    """
    Hybrid retriever combining dense vector retrieval with BM25 keyword retrieval.
    
    Uses Reciprocal Rank Fusion (RRF) to combine results from both retrievers.
    This provides better recall than either method alone, especially for
    queries that benefit from exact keyword matching.
    """
    
    name: str = "hybrid"
    
    def __init__(
        self,
        vector_store: Any,
        embedding_fn: Optional[Callable[[str], List[float]]] = None,
        keyword_index: Optional[Any] = None,
        top_k: int = 10,
        rrf_k: int = 60,
        dense_weight: float = 0.5,
        sparse_weight: float = 0.5,
        **kwargs
    ):
        """
        Initialize HybridRetriever.
        
        Args:
            vector_store: Vector store for dense retrieval
            embedding_fn: Function to generate embeddings
            keyword_index: Optional KeywordIndex for BM25 retrieval (created if not provided)
            top_k: Number of results to return
            rrf_k: RRF constant (default 60)
            dense_weight: Weight for dense retrieval results (default 0.5)
            sparse_weight: Weight for sparse/BM25 results (default 0.5)
        """
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        
        # Create or use provided keyword index
        if keyword_index is None:
            from praisonaiagents.knowledge.index import KeywordIndex
            self.keyword_index = KeywordIndex()
        else:
            self.keyword_index = keyword_index
    
    def add_to_keyword_index(
        self,
        texts: List[str],
        ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """
        Add documents to the keyword index.
        
        Call this when adding documents to keep the keyword index in sync
        with the vector store.
        
        Args:
            texts: List of text content
            ids: Optional list of document IDs
            metadatas: Optional list of metadata dicts
            
        Returns:
            List of document IDs
        """
        return self.keyword_index.add_documents(
            texts=texts,
            ids=ids,
            metadatas=metadatas,
        )
    
    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filter: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> List[Any]:
        """
        Retrieve using hybrid dense + sparse approach with RRF fusion.
        
        Args:
            query: Search query
            top_k: Number of results to return
            filter: Optional metadata filter
            
        Returns:
            List of RetrievalResult objects sorted by fused score
        """
        from praisonaiagents.knowledge.retrieval import RetrievalResult
        
        k = top_k or self.top_k
        # Fetch more results for fusion
        fetch_k = k * 2
        
        dense_results = []
        sparse_results = []
        
        # 1. Dense retrieval from vector store
        if self.embedding_fn:
            try:
                query_embedding = self.embedding_fn(query)
                raw_results = self.vector_store.query(
                    embedding=query_embedding,
                    top_k=fetch_k,
                    filter=filter,
                )
                
                for r in raw_results:
                    dense_results.append(_to_result(r))
            except Exception as e:
                logger.warning(f"Dense retrieval failed: {e}")
        
        # 2. Sparse retrieval from keyword index (BM25)
        try:
            raw_sparse = self.keyword_index.query(
                query=query,
                top_k=fetch_k,
                filter=filter,
            )
            
            for r in raw_sparse:
                sparse_results.append(RetrievalResult(
                    text=r.get("text", ""),
                    score=r.get("score", 0.0),
                    metadata=r.get("metadata", {}),
                    doc_id=r.get("id"),
                ))
        except Exception as e:
            logger.warning(f"Sparse retrieval failed: {e}")
        
        # 3. Fuse ranked passages from the enabled sources.
        if dense_results and sparse_results:
            sources = [
                (results, weight)
                for results, weight in (
                    (dense_results, self.dense_weight),
                    (sparse_results, self.sparse_weight),
                )
                if weight > 0
            ]
            total_weight = sum(weight for _, weight in sources)
            scores = {}
            passages = {}
            for results, weight in sources:
                # Keep the original RRF score scale when weights are equal.
                weight = weight * len(sources) / total_weight
                for rank, result in enumerate(results, start=1):
                    # Both source adapters produce passages without chunk indices.
                    key = (result.doc_id, result.text) if result.doc_id else result.text
                    scores[key] = scores.get(key, 0.0) + weight / (self.rrf_k + rank)
                    passages.setdefault(key, result)
            ranked = sorted(scores, key=scores.__getitem__, reverse=True)
            return [replace(passages[key], score=scores[key]) for key in ranked[:k]]
        elif dense_results:
            return dense_results[:k]
        elif sparse_results:
            return sparse_results[:k]
        else:
            return []


def register_default_retrievers():
    """Register all default retrievers with the registry."""
    from praisonaiagents.knowledge.retrieval import get_retriever_registry
    
    registry = get_retriever_registry()

    # Preserve any existing entry: an application (or a multi-tenant host) may
    # have already registered a custom retriever under a built-in name. Wiring
    # the wrapper defaults must never silently replace it, so register only
    # names that are not already present.
    existing = set(registry.list_retrievers())
    for name, factory in (
        ("basic", BasicRetriever),
        ("fusion", FusionRetriever),
        ("recursive", RecursiveRetriever),
        ("auto_merge", AutoMergeRetriever),
        ("hybrid", HybridRetriever),
    ):
        if name not in existing:
            registry.register(name, factory)

    logger.debug("Registered default retrievers")


# NOTE: No auto-registration at import time. Registering into the core-SDK
# global singleton as an import side effect violates the "core stays
# lightweight, wrapper does the heavy work at call time" principle and breaks
# multi-tenant runtimes / tests. Callers wire these into the SDK registry
# explicitly (see ``praisonai.adapters.register_default_adapters``), e.g.::
#
#     from praisonai.adapters.retrievers import register_default_retrievers
#     register_default_retrievers()
