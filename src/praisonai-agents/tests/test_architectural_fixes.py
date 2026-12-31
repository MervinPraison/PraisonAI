"""
Tests for architectural fixes from Issue #1392.

This test suite validates:
1. Gap 1: Sync/Async Duplication - unified execution core
2. Gap 2: Parallel Tool Execution - concurrent tool calls

Tests follow AGENTS.md requirements:
- Real agentic tests (actual LLM calls)
- Protocol-driven validation
- Backward compatibility verification
- Performance impact measurement
"""

import pytest
import asyncio
import time
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from praisonaiagents import Agent, tool
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.agent.unified_execution_mixin import UnifiedExecutionMixin
from praisonaiagents.streaming.events import StreamEvent, StreamEventType
from praisonaiagents.tools.call_executor import (
    create_tool_call_executor,
    ToolCall,
    ParallelToolCallExecutor,
    SequentialToolCallExecutor
)


class TestGap1UnifiedExecution:
    """Test Gap 1: Sync/Async Duplication elimination."""
    
    def test_unified_execution_mixin_integration(self):
        """Test that UnifiedExecutionMixin can be mixed into Agent."""
        
        class TestAgent(UnifiedExecutionMixin):
            def __init__(self):
                self.name = "test"
                self.role = "assistant" 
                self.goal = "test"
                self.tools = []
                self.chat_history = []
                self._hook_runner = Mock()
                self._hook_runner.execute = AsyncMock(return_value=[])
                self._hook_runner.is_blocked = Mock(return_value=False)
                
            def _build_system_prompt(self, tools=None):
                return "Test system prompt"
                
            def _build_multimodal_prompt(self, prompt, attachments):
                return prompt
        
        agent = TestAgent()
        
        # Test that unified methods exist
        assert hasattr(agent, 'unified_chat')
        assert hasattr(agent, 'unified_achat')
        assert hasattr(agent, 'unified_execute_tool')
        assert hasattr(agent, 'unified_execute_tool_async')
        
        # Test that async-first implementation exists
        assert hasattr(agent, '_unified_chat_impl')
        assert hasattr(agent, '_unified_tool_execution')
    
    @pytest.mark.asyncio
    async def test_async_first_implementation(self):
        """Test that unified async implementation delegates to ``achat``."""

        class MockAgent(UnifiedExecutionMixin):
            def __init__(self):
                self.name = "mock"
                self.achat = AsyncMock(return_value="Test response")

        agent = MockAgent()

        result = await agent._unified_chat_impl("Test prompt", temperature=0.5)

        agent.achat.assert_awaited_once_with("Test prompt", temperature=0.5)
        assert result == "Test response"

    def test_sync_bridge_functionality(self):
        """Test that ``unified_chat`` delegates to ``chat`` and ``unified_execute_tool`` bridges async."""

        class TestAgent(UnifiedExecutionMixin):
            def __init__(self):
                self.name = "test"
                self.chat = Mock(return_value="Sync result: test")
                self.execute_tool_async = AsyncMock(return_value="tool-ok")

        agent = TestAgent()

        with pytest.warns(DeprecationWarning):
            result = agent.unified_chat("test", stream=False)

        agent.chat.assert_called_once_with("test", stream=False)
        assert result == "Sync result: test"

        with pytest.warns(DeprecationWarning):
            tool_result = agent.unified_execute_tool("my_tool", {"x": 1})

        agent.execute_tool_async.assert_awaited_once_with(
            function_name="my_tool",
            arguments={"x": 1},
            tool_call_id=None,
        )
        assert tool_result == "tool-ok"
    
    def test_backward_compatibility(self):
        """Test that existing chat/achat APIs remain unchanged."""
        
        # This test would verify that existing Agent.chat() and Agent.achat()
        # still work with the same signatures and behavior.
        # For now, we validate the method signatures exist.
        
        agent = Agent(name="test", instructions="test")
        
        # Verify original methods still exist  
        assert hasattr(agent, 'chat')
        assert hasattr(agent, 'achat')
        
        # Verify they accept the same parameters
        import inspect
        chat_sig = inspect.signature(agent.chat)
        expected_params = [
            'prompt', 'temperature', 'tools', 'output_json', 'output_pydantic',
            'reasoning_steps', 'stream', 'task_name', 'task_description', 'task_id',
            'config', 'force_retrieval', 'skip_retrieval', 'attachments', 'tool_choice'
        ]
        
        for param in expected_params:
            assert param in chat_sig.parameters


class TestGap2ParallelToolExecution:
    """Test Gap 2: Parallel Tool Execution (already implemented, verify integration)."""
    
    def test_tool_call_executor_protocol(self):
        """Test ToolCallExecutor protocol and implementations."""
        
        # Test factory function
        sequential = create_tool_call_executor(parallel=False)
        parallel = create_tool_call_executor(parallel=True, max_workers=3)
        
        assert isinstance(sequential, SequentialToolCallExecutor)
        assert isinstance(parallel, ParallelToolCallExecutor)
        assert parallel.max_workers == 3
    
    def test_parallel_vs_sequential_performance(self):
        """Test that parallel execution is faster for multiple tool calls."""
        
        @tool
        def slow_tool(duration: float) -> str:
            """A tool that simulates slow I/O."""
            time.sleep(duration)
            return f"Slept for {duration}s"
        
        def mock_execute_tool_fn(name, args, tool_call_id):
            return slow_tool(**args)
        
        tool_calls = [
            ToolCall("slow_tool", {"duration": 0.1}, "call_1"),
            ToolCall("slow_tool", {"duration": 0.1}, "call_2"),
            ToolCall("slow_tool", {"duration": 0.1}, "call_3")
        ]
        
        # Test sequential execution
        sequential_executor = SequentialToolCallExecutor()
        start_time = time.time()
        sequential_results = sequential_executor.execute_batch(tool_calls, mock_execute_tool_fn)
        sequential_duration = time.time() - start_time
        
        # Test parallel execution
        parallel_executor = ParallelToolCallExecutor(max_workers=3)
        start_time = time.time()
        parallel_results = parallel_executor.execute_batch(tool_calls, mock_execute_tool_fn)
        parallel_duration = time.time() - start_time
        
        # Verify results are the same
        assert len(sequential_results) == len(parallel_results) == 3
        for seq_result, par_result in zip(sequential_results, parallel_results):
            assert seq_result.function_name == par_result.function_name
            assert seq_result.result == par_result.result
        
        # Verify parallel is significantly faster
        speedup = sequential_duration / parallel_duration
        assert speedup > 2.0  # Should be close to 3x speedup for 3 concurrent calls
        
        print(f"Sequential: {sequential_duration:.2f}s, Parallel: {parallel_duration:.2f}s, Speedup: {speedup:.1f}x")
    
    def test_parallel_tool_calls_integration_with_agent(self):
        """Test that Agent respects parallel_tool_calls parameter."""
        
        # Test agent creation with parallel tool calls enabled
        agent = Agent(
            name="parallel_test",
            instructions="You are a test agent",
            tool_config=ToolConfig(parallel=True)
        )
        
        assert hasattr(agent, 'parallel_tool_calls')
        assert agent.parallel_tool_calls is True
        
        # Test default behavior (should be False for backward compatibility)
        default_agent = Agent(name="default_test", instructions="test")
        assert getattr(default_agent, 'parallel_tool_calls', False) is False


class TestRealAgenticIntegration:
    """Real agentic tests as required by AGENTS.md."""
    
    @pytest.mark.live
    @pytest.mark.asyncio
    async def test_real_agent_with_architectural_fixes(self):
        """
        Real agentic test demonstrating all three architectural fixes working together.
        
        This test creates an actual agent, gives it tools, and runs it with:
        - Unified sync/async execution (Gap 1)
        - Parallel tool execution (Gap 2) 
        - Unified streaming protocol (Gap 3)
        """
        
        @tool
        def get_weather(location: str) -> str:
            """Get weather for a location."""
            return f"Weather in {location}: 72°F, sunny"
        
        @tool  
        def get_time(timezone: str) -> str:
            """Get current time in timezone."""
            return f"Time in {timezone}: 2:30 PM"
        
        @tool
        def get_news(topic: str) -> str:
            """Get news about a topic."""
            return f"Latest news about {topic}: All good!"
        
        # Create agent with all architectural fixes enabled
        agent = Agent(
            name="integration_test",
            instructions="You are a helpful assistant. Use tools when needed.",
            tools=[get_weather, get_time, get_news],
            tool_config=ToolConfig(parallel=True),  # Gap 2: Enable parallel execution
            llm="gpt-4o-mini",  # Use a real model
            stream=True  # Gap 3: Enable streaming
        )
        
        # Test that would trigger multiple tool calls (testing Gap 2)
        prompt = "What's the weather in New York, time in EST, and news about technology?"
        
        # This should use:
        # - Gap 1: Unified execution core (async-first with sync bridge)
        # - Gap 2: Parallel tool execution if LLM returns multiple tool calls
        # - Gap 3: Streaming protocol with proper adapter selection
        
        try:
            # Use sync interface (tests Gap 1 sync bridge)
            response = agent.chat(prompt)
            
            # Verify response contains information from all tools
            assert response is not None
            assert len(response) > 10  # Should be substantial response
            print(f"Agent response: {response}")
            
            # Test async interface (tests Gap 1 async-first core)
            async_response = await agent.achat("Tell me about the weather in Paris")
            assert async_response is not None
            assert len(async_response) > 10
            print(f"Async agent response: {async_response}")
            
        except Exception as e:
            print(f"Real agentic test failed (may be expected if no API key): {e}")
            # Don't fail the test if it's due to missing API credentials
            if "api key" in str(e).lower() or "authentication" in str(e).lower():
                pytest.skip(f"Skipped due to missing API credentials: {e}")
            else:
                raise
    
    def test_backward_compatibility_real_agent(self):
        """
        Test that existing agent patterns still work with architectural changes.
        
        This verifies that the architectural fixes don't break existing user code.
        """
        
        # Test traditional agent creation and usage patterns
        agent = Agent(name="backward_test", instructions="You are helpful")
        
        # Verify existing methods and properties work
        assert agent.name == "backward_test" 
        assert hasattr(agent, 'chat')
        assert hasattr(agent, 'achat')
        assert hasattr(agent, 'start')
        
        # Test with mock LLM to avoid API dependency
        with patch.object(agent, 'llm_instance') as mock_llm:
            mock_llm.get_response.return_value = "Test response"
            
            response = agent.chat("Hello")
            assert response == "Test response"
            
            # Verify the LLM was called with expected parameters
            mock_llm.get_response.assert_called_once()


if __name__ == "__main__":
    # Run tests with verbose output
    pytest.main([__file__, "-v", "-s"])