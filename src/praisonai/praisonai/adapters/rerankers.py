"""
Reranker Implementations for PraisonAI.

Provides concrete implementations of RerankerProtocol:
- LLMReranker: Uses LLM to rerank documents
- CrossEncoderReranker: Uses sentence-transformers cross-encoder
- CohereReranker: Uses Cohere rerank API
- AssetFeedReranker: Uses the AssetFeed rerank API (no extra dependency)
"""

import asyncio
import logging
from typing import Any, List, Optional

logger = logging.getLogger(__name__)

# Lazy import flags
_SENTENCE_TRANSFORMERS_AVAILABLE = None
_COHERE_AVAILABLE = None


def _check_sentence_transformers():
    """Check if sentence-transformers is available."""
    global _SENTENCE_TRANSFORMERS_AVAILABLE
    if _SENTENCE_TRANSFORMERS_AVAILABLE is None:
        import importlib.util
        _SENTENCE_TRANSFORMERS_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None
    return _SENTENCE_TRANSFORMERS_AVAILABLE


def _check_cohere():
    """Check if cohere is available."""
    global _COHERE_AVAILABLE
    if _COHERE_AVAILABLE is None:
        import importlib.util
        _COHERE_AVAILABLE = importlib.util.find_spec("cohere") is not None
    return _COHERE_AVAILABLE


class LLMReranker:
    """
    LLM-based reranker.
    
    Uses an LLM to score document relevance to a query.
    """
    
    name: str = "llm"
    
    def __init__(
        self,
        llm: Optional[Any] = None,
        model: Optional[str] = None,
        batch_size: int = 5,
        **kwargs
    ):
        self.llm = llm
        self.model = model or "gpt-4o-mini"
        self.batch_size = batch_size
        self._client = None
    
    def _get_client(self):
        """Get LLM client - returns self.llm if provided, otherwise None (use litellm)."""
        if self.llm:
            return self.llm
        return None  # Will use litellm directly
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Rerank documents using LLM scoring."""
        from praisonaiagents.knowledge.rerankers import RerankResult
        
        results = []
        
        # Process in batches
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i:i + self.batch_size]
            batch_results = self._score_batch(query, batch, start_idx=i)
            results.extend(batch_results)
        
        # Sort by score
        results.sort(key=lambda x: x.score, reverse=True)
        
        if top_k is not None:
            results = results[:top_k]
        
        return results
    
    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Async rerank — never blocks the caller's event loop.

        The underlying rerank() makes synchronous blocking calls (Cohere
        HTTP / torch inference / LLM call), so it is handed to
        asyncio.to_thread rather than run on the loop thread. Providers
        with a native async API (e.g. cohere.AsyncClient) should override
        this to await it directly.
        """
        return await asyncio.to_thread(
            self.rerank, query, documents, top_k, **kwargs
        )
    
    def _score_batch(self, query: str, documents: List[str], start_idx: int = 0) -> List[Any]:
        """Score a batch of documents."""
        from praisonaiagents.knowledge.rerankers import RerankResult
        
        results = []
        
        for i, doc in enumerate(documents):
            score = self._score_document(query, doc)
            results.append(RerankResult(
                text=doc,
                score=score,
                original_index=start_idx + i
            ))
        
        return results
    
    def _score_document(self, query: str, document: str) -> float:
        """Score a single document's relevance to query using litellm."""
        try:
            client = self._get_client()
            
            prompt = f"""Rate the relevance of this document to the query on a scale of 0 to 10.
Return ONLY a number between 0 and 10.

Query: {query}

Document: {document[:1000]}

Relevance score (0-10):"""
            
            # Check if client has a callable 'chat' method (PraisonAI Agent)
            if client is not None and hasattr(client, 'chat') and callable(getattr(client, 'chat', None)):
                # PraisonAI Agent or similar with callable chat method
                response = client.chat(prompt)
            else:
                # Use litellm for unified multi-provider support
                import litellm
                
                # litellm handles model-specific quirks automatically
                completion = litellm.completion(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=10
                )
                response = completion.choices[0].message.content
            
            # Parse score
            if response:
                try:
                    score = float(response.strip().split()[0])
                    return min(max(score / 10.0, 0.0), 1.0)  # Normalize to 0-1
                except (ValueError, IndexError):
                    pass
        except Exception as e:
            logger.warning(f"LLM scoring failed: {e}")
        
        return 0.5  # Default score


class CrossEncoderReranker:
    """
    Cross-encoder reranker using sentence-transformers.
    
    Uses a cross-encoder model for accurate relevance scoring.
    """
    
    name: str = "cross_encoder"
    
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        **kwargs
    ):
        if not _check_sentence_transformers():
            raise ImportError(
                "sentence-transformers is required for CrossEncoderReranker. "
                "Install with: pip install sentence-transformers"
            )
        
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Rerank documents using cross-encoder."""
        from praisonaiagents.knowledge.rerankers import RerankResult
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get scores
        scores = self.model.predict(pairs)
        
        # Create results
        results = []
        for i, (doc, score) in enumerate(zip(documents, scores)):
            results.append(RerankResult(
                text=doc,
                score=float(score),
                original_index=i
            ))
        
        # Sort by score
        results.sort(key=lambda x: x.score, reverse=True)
        
        if top_k is not None:
            results = results[:top_k]
        
        return results
    
    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Async rerank — never blocks the caller's event loop.

        The underlying rerank() makes synchronous blocking calls (Cohere
        HTTP / torch inference / LLM call), so it is handed to
        asyncio.to_thread rather than run on the loop thread. Providers
        with a native async API (e.g. cohere.AsyncClient) should override
        this to await it directly.
        """
        return await asyncio.to_thread(
            self.rerank, query, documents, top_k, **kwargs
        )


class CohereReranker:
    """
    Cohere reranker using Cohere's rerank API.
    """
    
    name: str = "cohere"
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "rerank-english-v3.0",
        **kwargs
    ):
        if not _check_cohere():
            raise ImportError(
                "cohere is required for CohereReranker. "
                "Install with: pip install cohere"
            )
        
        import os
        import cohere
        
        self.api_key = api_key or os.environ.get("COHERE_API_KEY")
        if not self.api_key:
            raise ValueError("COHERE_API_KEY environment variable or api_key parameter required")
        
        self.model = model
        self._client = cohere.Client(self.api_key)
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Rerank documents using Cohere API."""
        from praisonaiagents.knowledge.rerankers import RerankResult
        
        response = self._client.rerank(
            query=query,
            documents=documents,
            top_n=top_k or len(documents),
            model=self.model
        )
        
        results = []
        for r in response.results:
            results.append(RerankResult(
                text=documents[r.index],
                score=r.relevance_score,
                original_index=r.index
            ))
        
        return results
    
    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Async rerank — never blocks the caller's event loop.

        The underlying rerank() makes synchronous blocking calls (Cohere
        HTTP / torch inference / LLM call), so it is handed to
        asyncio.to_thread rather than run on the loop thread. Providers
        with a native async API (e.g. cohere.AsyncClient) should override
        this to await it directly.
        """
        return await asyncio.to_thread(
            self.rerank, query, documents, top_k, **kwargs
        )


class AssetFeedReranker:
    """
    AssetFeed reranker using the AssetFeed rerank API (https://assetfeed.com/models/reranker).

    Uses only the standard library. The API accepts up to 100 documents per
    request, so larger candidate lists are scored in batches of 100 and the
    scores are merged: every candidate is scored and ``top_k`` applies to the
    merged ranking.

    The service receives the query and candidate documents. AssetFeed may
    retain requests paid for with free-plan credits for up to 24 months and
    use them for model training. See https://assetfeed.com/inference-data-policy.

    Entry point (the adapter is registered by ``register_default_adapters``)::

        from praisonai.adapters import register_default_adapters
        from praisonaiagents.knowledge.rerankers import get_reranker_registry

        register_default_adapters()
        reranker = get_reranker_registry().get("assetfeed")  # reads ASSETFEED_API_KEY
        hits = reranker.rerank("query", documents, top_k=5)
    """

    name: str = "assetfeed"

    API_URL = "https://api.assetfeed.com/api/v1/models/rerank"
    MAX_DOCUMENTS = 100

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "assetfeed/assetfeed-rerank-v1",
        timeout: float = 60.0,
        **kwargs
    ):
        import os

        self.api_key = api_key or os.environ.get("ASSETFEED_API_KEY")
        if not self.api_key:
            raise ValueError("ASSETFEED_API_KEY environment variable or api_key parameter required")

        self.model = model
        self.timeout = timeout

    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Rerank documents using the AssetFeed API."""
        from praisonaiagents.knowledge.rerankers import RerankResult

        if not documents or (top_k is not None and top_k <= 0):
            return []
        scored = []
        for start in range(0, len(documents), self.MAX_DOCUMENTS):
            batch = documents[start:start + self.MAX_DOCUMENTS]
            for index, score in self._rerank_batch(query, batch, top_k):
                scored.append((start + index, score))
        # Scores of one model and query are comparable across batches.
        scored.sort(key=lambda x: x[1], reverse=True)
        if top_k:
            scored = scored[:top_k]
        return [
            RerankResult(text=documents[i], score=score, original_index=i)
            for i, score in scored
        ]

    def _rerank_batch(
        self, query: str, documents: List[str], top_k: Optional[int]
    ) -> list[tuple[int, float]]:
        """One API request for at most MAX_DOCUMENTS documents."""
        import json
        import math
        import urllib.error
        import urllib.request

        class RejectRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                # Send the query, documents, and credential to the fixed endpoint only.
                return None

        top_n = min(top_k, len(documents)) if top_k is not None else len(documents)
        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        }
        # The API rejects the default Python-urllib User-Agent.
        request = urllib.request.Request(
            self.API_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "praisonai-assetfeed-reranker",
            },
            method="POST",
        )
        opener = urllib.request.build_opener(RejectRedirect())
        try:
            with opener.open(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as e:
            hint = {
                401: "invalid or missing API key (https://assetfeed.com/api-keys)",
                402: "not enough credits (https://assetfeed.com/pricing)",
                429: "rate limit exceeded, retry later",
            }.get(e.code, e.reason)
            raise RuntimeError(f"AssetFeed rerank failed (HTTP {e.code}): {hint}") from e
        except (UnicodeError, ValueError) as e:
            raise RuntimeError("AssetFeed rerank returned invalid JSON") from e

        results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(results, list) or len(results) != top_n:
            raise RuntimeError(f"AssetFeed rerank expected {top_n} results for a batch")

        seen_indices: set[int] = set()
        ranked = []
        for result in results:
            if not isinstance(result, dict):
                raise RuntimeError("AssetFeed rerank returned an invalid result")
            index = result.get("index")
            if type(index) is not int or not 0 <= index < len(documents) or index in seen_indices:
                raise RuntimeError("AssetFeed rerank returned an invalid or duplicate batch index")
            score = result.get("relevance_score")
            if type(score) not in (int, float) or (isinstance(score, float) and not math.isfinite(score)):
                raise RuntimeError("AssetFeed rerank returned an invalid relevance score")
            seen_indices.add(index)
            ranked.append((index, score))
        return ranked

    async def arerank(
        self,
        query: str,
        documents: List[str],
        top_k: Optional[int] = None,
        **kwargs
    ) -> List[Any]:
        """Async rerank, run in a worker thread so the event loop is not blocked."""
        return await asyncio.to_thread(
            self.rerank, query, documents, top_k, **kwargs
        )


def register_default_rerankers():
    """Register all default rerankers with the registry."""
    from praisonaiagents.knowledge.rerankers import get_reranker_registry
    
    registry = get_reranker_registry()

    # Preserve any existing entry: an application (or a multi-tenant host) may
    # have already registered a custom reranker under a built-in name. Wiring
    # the wrapper defaults must never silently replace it, so register only
    # names that are not already present.
    existing = set(registry.list_rerankers())

    # LLM reranker is always available
    if "llm" not in existing:
        registry.register("llm", LLMReranker)

    # Cross-encoder if available
    if "cross_encoder" not in existing and _check_sentence_transformers():
        registry.register("cross_encoder", CrossEncoderReranker)

    # Cohere if available
    if "cohere" not in existing and _check_cohere():
        registry.register("cohere", CohereReranker)

    # AssetFeed needs no optional dependency
    if "assetfeed" not in existing:
        registry.register("assetfeed", AssetFeedReranker)

    logger.debug("Registered default rerankers")


# NOTE: No auto-registration at import time. Probing for sentence-transformers
# / cohere on disk and registering into the core-SDK global singleton as an
# import side effect violates the "core stays lightweight, wrapper does the
# heavy work at call time" principle and breaks multi-tenant runtimes / tests.
# Callers wire these into the SDK registry explicitly (see
# ``praisonai.adapters.register_default_adapters``), e.g.::
#
#     from praisonai.adapters.rerankers import register_default_rerankers
#     register_default_rerankers()
