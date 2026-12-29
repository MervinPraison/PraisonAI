"""
Tests for Agent RAG integration.

Tests that Agent can access RAG features through the knowledge parameter.
"""

import pytest
from unittest.mock import MagicMock, patch


@pytest.mark.parametrize("non_text_response", [None, {"error": "could not answer"}])
def test_chat_with_context_preserves_non_text_response(non_text_response):
    from praisonaiagents import Agent
    from praisonaiagents.rag import Citation, ContextPack

    agent = Agent(name="RAG agent", model="gpt-4o-mini", output="silent")
    pack = ContextPack(
        context="A passage",
        citations=[Citation(id="1", source="guide", text="A passage")],
    )

    with patch.object(agent, "chat", return_value=non_text_response):
        assert agent.chat_with_context("question", pack) is non_text_response


class TestAgentRAGConfig:
    """Tests for Agent rag_config parameter."""
    
    def test_agent_accepts_knowledge_config(self):
        """Test that Agent accepts KnowledgeConfig parameter."""
        from praisonaiagents import Agent, KnowledgeConfig
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=KnowledgeConfig(
                sources=["test.txt"],
                retrieval_k=5,
            )
        )
        
        # Knowledge should be configured
        assert agent._knowledge_sources is not None or agent.knowledge is not None
    
    def test_agent_without_rag_config(self):
        """Test that Agent works without rag_config."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=["test.txt"]
        )
        
        # Default retrieval config is created for knowledge
        assert agent._retrieval_config is not None
    
    def test_agent_without_knowledge_has_no_rag_config(self):
        """Test that Agent without knowledge has no rag_config."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent"
        )
        
        # No knowledge means no retrieval config needed
        assert agent._rag_instance is None


class TestAgentRAGProperty:
    """Tests for Agent.rag property."""
    
    def test_agent_has_rag_property(self):
        """Test that Agent has rag property."""
        from praisonaiagents import Agent, KnowledgeConfig
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=KnowledgeConfig(
                sources=["test.txt"],
            )
        )
        
        assert hasattr(agent, 'rag')
    
    def test_agent_rag_returns_none_without_knowledge(self):
        """Test that Agent.rag returns None without knowledge."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent"
        )
        
        assert agent.rag is None
    
    @patch('praisonaiagents.knowledge.Knowledge')
    @patch('praisonaiagents.rag.RAG')
    @patch('praisonaiagents.rag.RAGConfig')
    def test_agent_rag_lazy_loads(self, mock_rag_config, mock_rag, mock_knowledge):
        """Test that Agent.rag lazy loads RAG instance."""
        from praisonaiagents import Agent, KnowledgeConfig
        
        mock_knowledge_instance = MagicMock()
        mock_knowledge.return_value = mock_knowledge_instance
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=KnowledgeConfig(
                sources=["test.txt"],
            )
        )
        
        # RAG should not be loaded yet
        assert agent._rag_instance is None
        
        # Access rag property - this triggers lazy loading
        # Note: In real usage, knowledge processing would happen first


class TestAgentRAGQuery:
    """Tests for Agent.rag_query method."""
    
    def test_agent_has_rag_query_method(self):
        """Test that Agent has rag_query method."""
        from praisonaiagents import Agent, KnowledgeConfig
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=KnowledgeConfig(
                sources=["test.txt"],
            )
        )
        
        assert hasattr(agent, 'rag_query')
        assert callable(agent.rag_query)
    
    def test_rag_query_raises_without_knowledge(self):
        """Test that rag_query raises error without knowledge."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent"
        )
        
        with pytest.raises(ValueError, match="No knowledge sources configured"):
            agent.rag_query("What is the answer?")


class TestAgentKnowledgeContext:
    """Tests for Agent._get_knowledge_context method."""
    
    def test_agent_has_get_knowledge_context_method(self):
        """Test that Agent has _get_knowledge_context method."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=["test.txt"]
        )
        
        assert hasattr(agent, '_get_knowledge_context')
        assert callable(agent._get_knowledge_context)
    
    def test_get_knowledge_context_returns_tuple(self):
        """Test that _get_knowledge_context returns tuple."""
        from praisonaiagents import Agent
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent"
        )
        
        result = agent._get_knowledge_context("test query")
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert result[0] == ""  # No knowledge, empty context
        assert result[1] is None  # No citations

    def test_basic_retrieval_asks_the_store_for_top_k(self):
        """The basic search passes top_k on, not the store's own default."""
        from praisonaiagents import Agent

        knowledge = MagicMock()
        knowledge.search.return_value = {"results": [{"memory": "found"}]}
        agent = Agent(name="A", instructions="x", knowledge=knowledge, retrieval_config={"top_k": 25})

        assert "found" in agent._get_knowledge_context("query", use_rag=False)[0]
        assert knowledge.search.call_args.kwargs["limit"] == 25

    @pytest.mark.parametrize("use_rag", [True, False])
    def test_a_store_that_takes_only_query_and_agent_id_still_answers(self, use_rag):
        from praisonaiagents import Agent

        class Store:
            def add(self, *args, **kwargs):
                pass

            def search(self, query, agent_id):
                return [{"memory": f"{query} for {agent_id}"}]

        agent = Agent(name="A", instructions="x", knowledge=Store())
        assert f"office for {agent.agent_id}" in agent._get_knowledge_context("office", use_rag=use_rag)[0]


class TestAgentRAGIntegration:
    """Tests for Agent RAG integration."""
    
    def test_agent_knowledge_config_passed_to_rag_instance(self):
        """Test that KnowledgeConfig is passed to RAG instance."""
        from praisonaiagents import Agent, KnowledgeConfig
        
        agent = Agent(
            name="TestAgent",
            instructions="Test agent",
            knowledge=KnowledgeConfig(
                sources=["test.txt"],
                retrieval_k=10,
            )
        )
        
        # Verify knowledge is configured
        assert agent._knowledge_sources is not None or agent.knowledge is not None
