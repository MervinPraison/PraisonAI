"""
Live integration tests for Agent + RAG integration.

These tests require:
- PRAISONAI_LIVE_TESTS=1 environment variable
- OPENAI_API_KEY environment variable

Run with: PRAISONAI_LIVE_TESTS=1 pytest -m live tests/integration/agent/ -v
"""

import pytest
import tempfile
from pathlib import Path

pytest.importorskip("chromadb")


@pytest.fixture
def sample_documents():
    """Create sample documents for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create sample documents
        doc1 = Path(tmpdir) / "doc1.txt"
        doc1.write_text("""
        The capital of France is Paris.
        Paris is known for the Eiffel Tower.
        France is a country in Western Europe.
        """)
        
        doc2 = Path(tmpdir) / "doc2.txt"
        doc2.write_text("""
        Python was created by Guido van Rossum.
        Python is a high-level programming language.
        Python emphasizes code readability.
        """)
        
        doc3 = Path(tmpdir) / "doc3.txt"
        doc3.write_text("""
        Machine learning is a subset of artificial intelligence.
        Deep learning uses neural networks with many layers.
        AI is transforming many industries.
        """)
        
        yield tmpdir


@pytest.fixture
def openai_api_key():
    """Get OpenAI API key from environment."""
    import os
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        pytest.skip("OPENAI_API_KEY not set")
    return key


def _rag_agent(sample_documents, collection, retrieval_k=None):
    """Agent whose knowledge is the sample docs, in a store private to this test.

    The Agent indexes its own sources under its own scope, so no separate
    Knowledge() pre-indexing is needed.
    """
    from praisonaiagents import Agent, KnowledgeConfig

    config = KnowledgeConfig(
        sources=[str(doc) for doc in Path(sample_documents).glob("*.txt")],
        vector_store={
            "provider": "chroma",
            "config": {"collection_name": collection, "path": f"{sample_documents}/.{collection}"},
        },
    )
    if retrieval_k is not None:
        config.retrieval_k = retrieval_k
    return Agent(
        name="TestAgent",
        instructions="You are a helpful assistant that answers questions based on provided knowledge.",
        # Pinned: the openai_api_key fixture gates on an OpenAI key, so an
        # inherited OPENAI_MODEL_NAME must not route these calls elsewhere.
        llm="gpt-4o-mini",
        knowledge=config,
    )


@pytest.mark.live
class TestAgentRAGLiveQuery:
    """Live tests for Agent RAG query functionality."""
    
    def test_agent_rag_query_with_citations(self, openai_api_key, sample_documents):
        """Test Agent.rag_query returns answer with citations."""
        agent = _rag_agent(sample_documents, "test_agent_live", retrieval_k=3)
        
        # Use agent.rag_query for RAG with citations
        result = agent.rag_query("What is the capital of France?")
        
        # Assertions
        assert result.answer is not None
        assert len(result.answer) > 0
        assert "paris" in result.answer.lower() or "france" in result.answer.lower()
        assert result.citations is not None
        assert len(result.citations) > 0
    
    def test_agent_rag_property_access(self, openai_api_key, sample_documents):
        """Test Agent.rag property provides RAG instance."""
        agent = _rag_agent(sample_documents, "test_agent_rag_prop")
        
        # Access RAG through property
        rag = agent.rag
        assert rag is not None
        
        # Query through RAG directly
        result = rag.query("Who created Python?", user_id=agent.user_id, agent_id=agent.agent_id)
        assert "guido" in result.answer.lower() or "rossum" in result.answer.lower()


@pytest.mark.live
class TestAgentRAGLiveStreaming:
    """Live tests for Agent RAG streaming functionality."""
    
    def test_agent_rag_stream(self, openai_api_key, sample_documents):
        """Test Agent.rag.stream produces chunks."""
        agent = _rag_agent(sample_documents, "test_agent_stream")
        
        # Stream through RAG
        chunks = []
        for chunk in agent.rag.stream("Tell me about machine learning",
                                      user_id=agent.user_id, agent_id=agent.agent_id):
            chunks.append(chunk)
        
        # Should have multiple chunks
        assert len(chunks) >= 1
        
        # Combined response should be meaningful
        full_response = "".join(chunks)
        assert len(full_response) > 10


@pytest.mark.live
class TestAgentRAGLiveCitations:
    """Live tests for Agent RAG citation functionality."""
    
    def test_agent_citations_have_source_info(self, openai_api_key, sample_documents):
        """Test that Agent RAG citations have proper source information."""
        agent = _rag_agent(sample_documents, "test_agent_citations", retrieval_k=5)
        
        result = agent.rag_query("What is the capital of France?")
        
        # Check citations
        assert result.has_citations
        
        # Citations should have scores
        for citation in result.citations:
            assert citation.id is not None
            assert citation.text is not None
            assert len(citation.text) > 0
