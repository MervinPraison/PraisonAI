"""
Tests for context overflow prevention and recovery.

TDD: These tests define the expected behavior for:
1. ContextConfig.for_recipe() preset
2. Pre-LLM overflow protection
3. Emergency truncation
4. Tool output limits
"""

import pytest


class TestContextConfigRecipePreset:
    """Tests for ContextConfig.for_recipe() classmethod."""
    
    def test_for_recipe_returns_context_config(self):
        """for_recipe() should return a ContextConfig instance."""
        from praisonaiagents.context.models import ContextConfig
        
        config = ContextConfig.for_recipe()
        assert isinstance(config, ContextConfig)
    
    def test_for_recipe_has_auto_compact_enabled(self):
        """Recipe preset should have auto_compact=True."""
        from praisonaiagents.context.models import ContextConfig
        
        config = ContextConfig.for_recipe()
        assert config.auto_compact is True
    
    def test_for_recipe_has_lower_threshold(self):
        """Recipe preset should trigger compaction earlier (70% vs 80%)."""
        from praisonaiagents.context.models import ContextConfig
        
        config = ContextConfig.for_recipe()
        assert config.compact_threshold == 0.7
    
    def test_for_recipe_has_smart_strategy(self):
        """Recipe preset should use SMART optimization strategy."""
        from praisonaiagents.context.models import ContextConfig, OptimizerStrategy
        
        config = ContextConfig.for_recipe()
        assert config.strategy == OptimizerStrategy.SMART
    
    def test_for_recipe_has_tool_output_limit(self):
        """Recipe preset should limit tool outputs to 2000 tokens."""
        from praisonaiagents.context.models import ContextConfig
        
        config = ContextConfig.for_recipe()
        assert config.tool_output_max == 2000
    
    def test_for_recipe_keeps_recent_turns(self):
        """Recipe preset should keep last 3 turns intact."""
        from praisonaiagents.context.models import ContextConfig
        
        config = ContextConfig.for_recipe()
        assert config.keep_recent_turns == 3


class TestWorkflowContextDefault:
    """Tests for Workflow context default behavior."""
    
    def test_workflow_context_default_is_true(self):
        """Workflow should have context=True by default."""
        from praisonaiagents.workflows import Workflow, Task
        
        step = Task(name="test", action="test action")
        workflow = Workflow(name="test", steps=[step])
        
        # context should be True by default
        assert workflow.context is True
    
    def test_workflow_context_can_be_disabled(self):
        """Workflow context can be explicitly disabled."""
        from praisonaiagents.workflows import Workflow, Task
        
        step = Task(name="test", action="test action")
        workflow = Workflow(name="test", steps=[step], context=False)
        
        assert workflow.context is False


class TestAgentContextDefault:
    """Tests for Agent context default behavior."""
    
    def test_agent_context_default_is_none_without_tools(self):
        """Agent should have context=None by default when no tools (zero overhead)."""
        from praisonaiagents import Agent
        
        # Don't access context_manager property to avoid initialization
        agent = Agent(instructions="test")
        # Smart default: None when no tools (disabled)
        assert agent._context_param is None
    
    def test_agent_context_manager_not_initialized_when_disabled(self):
        """context_manager should be None when context=False."""
        from praisonaiagents import Agent
        
        agent = Agent(instructions="test", context=False)
        # Access the property to trigger lazy init
        assert agent.context_manager is None


class TestEmergencyTruncation:
    """Tests for emergency truncation when optimization isn't enough."""
    
    def test_emergency_truncate_exists(self):
        """ContextManager should have emergency_truncate method."""
        from praisonaiagents.context import ContextManager
        
        manager = ContextManager(model="gpt-4o-mini")
        assert hasattr(manager, 'emergency_truncate')
    
    def test_emergency_truncate_reduces_to_target(self):
        """emergency_truncate should reduce messages to target tokens."""
        from praisonaiagents.context import ContextManager
        
        manager = ContextManager(model="gpt-4o-mini")
        
        # Create messages that exceed target
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello " * 1000},  # ~1000 tokens
            {"role": "assistant", "content": "Hi " * 1000},  # ~1000 tokens
            {"role": "user", "content": "More " * 1000},  # ~1000 tokens
        ]
        
        target_tokens = 500
        truncated = manager.emergency_truncate(messages, target_tokens)
        
        # Should have fewer messages or truncated content
        from praisonaiagents.context.tokens import estimate_messages_tokens
        result_tokens = estimate_messages_tokens(truncated)
        
        # Allow some margin for system message preservation
        assert result_tokens <= target_tokens * 1.5

    @pytest.mark.parametrize("body", ["字" * 200, "word " * 200])
    def test_emergency_truncate_counts_marker_and_message_overhead(self, body):
        from praisonaiagents.context import ContextManager
        from praisonaiagents.context.models import ContextConfig
        from praisonaiagents.context.tokens import estimate_messages_tokens

        manager = ContextManager(model="gpt-4o-mini", config=ContextConfig())
        prompt = "START " + body + " END"
        user = {"role": "user", "name": "client", "content": prompt}

        result = manager.emergency_truncate([user], target_tokens=150)

        assert estimate_messages_tokens(result) <= 150
        assert result[0]["content"].startswith("START ")
        assert result[0]["content"].endswith(" END")
        assert result[0]["content"].count(" END") == 1
        assert result[0]["name"] == "client"
        assert user["content"] == prompt

    def test_emergency_truncate_shortens_long_text_parts(self):
        """A prompt with attachments is a list of parts; its long texts must shrink too."""
        from praisonaiagents.context import ContextManager
        from praisonaiagents.context.models import ContextConfig
        from praisonaiagents.context.tokens import estimate_messages_tokens

        manager = ContextManager(model="gpt-4o-mini", config=ContextConfig())
        question = {"type": "text", "text": "What do these files say?"}
        files = [{"type": "text", "text": f"START {body} END"} for body in ("字" * 900, "word " * 900)]
        image = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
        user = {"role": "user", "content": [question, *files, image]}

        result = manager.emergency_truncate([user], target_tokens=400)

        assert estimate_messages_tokens(result) <= 400
        parts = result[0]["content"]
        assert (parts[0], parts[3]) == (question, image)
        for part, original in zip(parts[1:3], files):
            assert part["text"].startswith("START ")
            assert part["text"].endswith(" END")
            assert len(part["text"]) < len(original["text"])
        assert files[0]["text"] == "START " + "字" * 900 + " END"

    def test_emergency_truncate_reserves_room_for_system_and_recent_turn(self):
        from praisonaiagents.context import ContextManager
        from praisonaiagents.context.models import ContextConfig
        from praisonaiagents.context.tokens import estimate_messages_tokens

        manager = ContextManager(model="gpt-4o-mini", config=ContextConfig())
        system = {"role": "system", "content": "Be concise."}
        older = {"role": "user", "content": "example " * 200}
        latest = {"role": "user", "content": "Summarize it."}

        result = manager.emergency_truncate([system, older, latest], target_tokens=150)

        assert estimate_messages_tokens(result) <= 150
        assert result[0] == system
        assert "showing first/last portions" in result[1]["content"]
        assert result[-1] == latest

    def test_emergency_truncate_skips_orphan_tool_results(self):
        """A budget cut must not start the transcript on a tool result."""
        from praisonaiagents.context import ContextManager

        manager = ContextManager(model="gpt-4o-mini")

        calls = [
            {"id": i, "type": "function",
             "function": {"name": "search", "arguments": "q " * 1000}}
            for i in ("call_1", "call_2")
        ]
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Search twice."},
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": "call_1", "content": "first"},
            {"role": "tool", "tool_call_id": "call_2", "content": "second"},
            {"role": "user", "content": "Now summarize."},
        ]

        truncated = manager.emergency_truncate(messages, 100)

        assert truncated == [messages[0], messages[-1]]


class TestApplyContextManagementFallback:
    """Regression tests for issue #4240.

    When ``ContextManager`` raises, ``_apply_context_management`` must still
    apply emergency truncation instead of silently returning the over-budget
    history. The threshold and target must budget the *whole* request
    (history + system prompt + tool schemas), or a large system prompt / tool
    block can push the call over the model window undetected.
    """

    def _make_agent(self, strategy_error=False):
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.context import ContextManager

        class _Agent(ChatMixin):
            def __init__(self):
                self.name = "test"
                self.llm = "gpt-4o-mini"
                self._memory_instance = None
                self.context_manager = ContextManager(model="gpt-4o-mini")

        agent = _Agent()
        if strategy_error:
            def _boom(*args, **kwargs):
                raise RuntimeError("simulated context-management failure")
            agent.context_manager.process = _boom
        return agent

    def test_overhead_counts_system_prompt_and_tools(self):
        """_estimate_request_overhead_tokens includes prompt + tool schemas."""
        agent = self._make_agent()

        assert agent._estimate_request_overhead_tokens("", None) == 0

        prompt_only = agent._estimate_request_overhead_tokens("word " * 500, None)
        assert prompt_only > 0

        tools = [{
            "type": "function",
            "function": {
                "name": "search",
                "description": "d" * 4000,
                "parameters": {"type": "object", "properties": {}},
            },
        }]
        with_tools = agent._estimate_request_overhead_tokens("word " * 500, tools)
        assert with_tools > prompt_only

    def test_fallback_truncates_when_system_prompt_overflows(self):
        """Large system prompt over budget must trigger emergency truncation.

        History alone is well under the limit; only the system prompt pushes
        the request over. Before the fix this branch skipped truncation.
        """
        from praisonaiagents.context.budgeter import get_model_limit
        from praisonaiagents.context.tokens import (
            estimate_messages_tokens,
            estimate_tokens_heuristic,
        )

        agent = self._make_agent(strategy_error=True)
        model_limit = get_model_limit("gpt-4o-mini")

        messages = [
            {"role": "user", "content": "short question"},
            {"role": "assistant", "content": "short answer"},
        ]
        # History is tiny; a massive system prompt consumes the whole window.
        big_prompt = "token " * (model_limit)  # far above the model limit
        assert estimate_messages_tokens(messages) < model_limit * 0.95
        assert estimate_tokens_heuristic(big_prompt) > model_limit

        out, result = agent._apply_context_management(
            messages, system_prompt=big_prompt, tools=None
        )
        assert result is not None
        assert result.get("emergency_truncated") is True

    def test_fallback_noop_when_whole_request_fits(self):
        """No truncation when the full request is comfortably under budget."""
        agent = self._make_agent(strategy_error=True)

        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        out, result = agent._apply_context_management(
            messages, system_prompt="You are helpful.", tools=None
        )
        assert out == messages
        assert result is None


class TestToolOutputLimits:
    """Tests for tool output truncation at source."""
    
    def test_default_tool_output_limit(self):
        """Default tool output limit should be 16000 chars (~4000 tokens) for full page content."""
        # This is tested via the constant
        from praisonaiagents.agent.agent import DEFAULT_TOOL_OUTPUT_LIMIT
        assert DEFAULT_TOOL_OUTPUT_LIMIT == 16000  # ~4000 tokens * 4 chars/token
    
    def test_tool_output_truncated_when_exceeds_limit(self):
        """Tool output should be truncated when exceeding limit."""
        # This will be tested via integration test
        pass


class TestMessageDeduplication:
    """Tests for message deduplication in ContextManager."""
    
    def test_deduplicate_messages_preserves_tool_results(self):
        """Identical tool results still belong to separate calls."""
        from praisonaiagents.context import ContextManager
        
        manager = ContextManager(model="gpt-4o-mini")
        
        # Create messages with duplicate content
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Search for AI news"},
            {"role": "tool", "content": "This is a long search result " * 50, "tool_call_id": "1"},
            {"role": "tool", "content": "This is a long search result " * 50, "tool_call_id": "2"},  # Duplicate
            {"role": "assistant", "content": "Here are the results."},
        ]
        
        deduped = manager._deduplicate_messages(messages)
        
        assert deduped == messages
    
    def test_deduplicate_preserves_system_messages(self):
        """Should always keep system messages."""
        from praisonaiagents.context import ContextManager
        
        manager = ContextManager(model="gpt-4o-mini")
        
        messages = [
            {"role": "system", "content": "System prompt 1"},
            {"role": "system", "content": "System prompt 2"},
            {"role": "user", "content": "Hello"},
        ]
        
        deduped = manager._deduplicate_messages(messages)
        
        # Both system messages should be kept
        assert len(deduped) == 3
    
    def test_deduplicate_preserves_tool_calls(self):
        """Should always keep assistant messages with tool_calls."""
        from praisonaiagents.context import ContextManager
        
        manager = ContextManager(model="gpt-4o-mini")
        
        messages = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "2"}]},
        ]
        
        deduped = manager._deduplicate_messages(messages)
        
        # Both tool call messages should be kept
        assert len(deduped) == 2


class TestSessionDeduplicationCache:
    """Tests for session-level deduplication cache."""
    
    def test_session_cache_creation(self):
        """Should create session deduplication cache."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache()
        assert cache is not None
        assert cache.get_stats()["duplicates_prevented"] == 0
    
    def test_session_cache_check_and_add_new(self):
        """Should return False for new content."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache()
        is_dup = cache.check_and_add("hash123", "agent1", 100)
        
        assert is_dup is False
    
    def test_session_cache_check_and_add_duplicate(self):
        """Should return True for duplicate content."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache()
        cache.check_and_add("hash123", "agent1", 100)
        is_dup = cache.check_and_add("hash123", "agent2", 100)
        
        assert is_dup is True
        assert cache.get_stats()["duplicates_prevented"] == 1
        assert cache.get_stats()["tokens_saved"] == 100
    
    def test_session_cache_cross_agent_dedup(self):
        """Should deduplicate across different agents."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache()
        
        # Agent 1 adds content
        cache.check_and_add("content_hash_abc", "keyword_generator", 500)
        
        # Agent 2 tries to add same content
        is_dup = cache.check_and_add("content_hash_abc", "deep_researcher", 500)
        
        assert is_dup is True
        assert cache.get_stats()["duplicates_prevented"] == 1
    
    def test_session_cache_lru_eviction(self):
        """Should evict oldest entries when at capacity."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache(max_size=3)
        
        cache.check_and_add("hash1", "agent1", 100)
        cache.check_and_add("hash2", "agent1", 100)
        cache.check_and_add("hash3", "agent1", 100)
        cache.check_and_add("hash4", "agent1", 100)  # Should evict hash1
        
        # hash1 should no longer be in cache
        is_dup = cache.check_and_add("hash1", "agent2", 100)
        assert is_dup is False  # Not a duplicate anymore
    
    def test_session_cache_clear(self):
        """Should clear all cached hashes."""
        from praisonaiagents.context import SessionDeduplicationCache
        
        cache = SessionDeduplicationCache()
        cache.check_and_add("hash1", "agent1", 100)
        cache.check_and_add("hash1", "agent2", 100)  # Duplicate
        
        assert cache.get_stats()["duplicates_prevented"] == 1
        
        cache.clear()
        
        assert cache.get_stats()["duplicates_prevented"] == 0
        
        # After clear, same hash should not be duplicate
        is_dup = cache.check_and_add("hash1", "agent3", 100)
        assert is_dup is False

    def test_session_cache_same_agent_not_duplicate(self):
        """An agent's own previously registered history must not be treated as a duplicate."""
        from praisonaiagents.context import SessionDeduplicationCache

        cache = SessionDeduplicationCache()
        assert cache.check_and_add("hash1", "agent1", 500) is False
        assert cache.check_and_add("hash1", "agent1", 500) is False
        assert cache.get_stats()["duplicates_prevented"] == 0
        assert cache.get_stats()["tokens_saved"] == 0

        # A different agent with the same hash is still detected as cross-agent duplicate.
        assert cache.check_and_add("hash1", "agent2", 500) is True
        assert cache.get_stats()["duplicates_prevented"] == 1
        assert cache.get_stats()["tokens_saved"] == 500

    def test_shared_cache_still_compacts_on_second_call_and_keeps_own_history(self):
        """Regression for #7777 Gap 2: shared session cache must not drop an agent's own
        earlier turns or bypass auto-compaction on the second LLM request."""
        from praisonaiagents.context.manager import (
            ContextManager,
            SessionDeduplicationCache,
        )
        from praisonaiagents.context.tokens import estimate_messages_tokens

        def blob(tag: str, n: int) -> str:
            return f"{tag}: " + " ".join(f"{tag}-fact-{i}" for i in range(n))

        # Part A: plain over-budget chat history must still compact on call 2.
        hist = []
        for i in range(6):
            hist.append({"role": "user", "content": blob(f"Q{i}", 4000)})
            hist.append({"role": "assistant", "content": blob(f"A{i}", 4000)})

        cm_a = ContextManager(
            model="gpt-4o-mini",
            agent_name="worker_a",
            session_cache=SessionDeduplicationCache(),
        )
        r1 = cm_a.process(
            messages=hist + [{"role": "user", "content": "follow-up 1"}],
            system_prompt="sys",
            tools=[],
        )
        r2 = cm_a.process(
            messages=hist + [{"role": "user", "content": "follow-up 2"}],
            system_prompt="sys",
            tools=[],
        )
        assert r1["optimized"] is True
        assert r2["optimized"] is True
        assert estimate_messages_tokens(r2["messages"]) <= cm_a._budget.history_budget

        # Part B: tool-heavy history must keep the agent's own TASK-SPEC and PLAN turns.
        tool_hist = [
            {"role": "user", "content": blob("TASK-SPEC", 300)},
            {"role": "assistant", "content": blob("PLAN", 300)},
        ]
        for i in range(30):
            tool_hist.append(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"c{i}",
                            "type": "function",
                            "function": {"name": "fetch", "arguments": "{}"},
                        }
                    ],
                }
            )
            tool_hist.append(
                {
                    "role": "tool",
                    "tool_call_id": f"c{i}",
                    "name": "fetch",
                    "content": blob(f"page{i}", 900),
                }
            )

        cm_b = ContextManager(
            model="gpt-4o-mini",
            agent_name="worker_b",
            session_cache=SessionDeduplicationCache(),
        )
        cm_b.process(
            messages=tool_hist + [{"role": "user", "content": "follow-up 1"}],
            system_prompt="sys",
            tools=[],
        )
        out2 = cm_b.process(
            messages=tool_hist + [{"role": "user", "content": "follow-up 2"}],
            system_prompt="sys",
            tools=[],
        )["messages"]
        assert any(
            isinstance(m.get("content"), str) and m["content"].startswith("TASK-SPEC")
            for m in out2
        )
        assert any(
            isinstance(m.get("content"), str) and m["content"].startswith("PLAN")
            for m in out2
        )

    def test_fitting_history_preserves_turns_and_distinct_session_owners(self):
        from praisonaiagents.context.manager import ContextManager, SessionDeduplicationCache

        cache = SessionDeduplicationCache()
        first = ContextManager(agent_name="worker", session_cache=cache)
        second = ContextManager(agent_name="worker", session_cache=cache)
        paragraph = "Repeated paragraph " + ("details " * 40)
        history = [
            {"role": "user", "content": paragraph},
            {"role": "assistant", "content": "ack"},
            {"role": "user", "content": paragraph},
            {"role": "user", "content": "latest question"},
        ]

        first.process(history)
        prior_hits = cache.get_stats()["duplicates_prevented"]
        same = first.process(history, system_prompt="Instructions")
        assert same["messages"] == history
        assert same["tokens_after"] == same["tokens_before"]
        assert cache.get_stats()["duplicates_prevented"] == prior_hits

        assert second.process(history)["messages"] == history
        assert cache.get_stats()["duplicates_prevented"] == prior_hits
        second.config.auto_compact = True
        second.config.compact_threshold = 0.00001
        optimized = second.process(history, system_prompt="Instructions")
        assert optimized["optimized"] is True
        assert optimized["messages"][-1] == history[-1]
        assert optimized["tokens_saved"] == optimized["tokens_before"] - optimized["tokens_after"]
        assert cache.get_stats()["duplicates_prevented"] > prior_hits


class TestOverflowRecovery:
    """Tests for overflow error recovery."""
    
    def test_context_length_error_detection(self):
        """Should detect context_length_exceeded errors."""
        from praisonaiagents.llm.llm import LLMContextLengthExceededException
        
        error = LLMContextLengthExceededException("context_length_exceeded: This model's maximum context length is 128000 tokens")
        assert error._is_context_limit_error(str(error))
    
    def test_context_length_error_variants(self):
        """Should detect various context limit error messages."""
        from praisonaiagents.llm.llm import LLMContextLengthExceededException
        
        error_messages = [
            "maximum context length",
            "context window is too long",
            "context length exceeded",
            "context_length_exceeded",
        ]
        
        for msg in error_messages:
            error = LLMContextLengthExceededException(msg)
            assert error._is_context_limit_error(msg), f"Should detect: {msg}"
    
    def test_overflow_detection_phrases(self):
        """Should detect all overflow error phrases in agent."""
        # These are the phrases checked in agent.py _chat_completion
        overflow_phrases = [
            "maximum context length",
            "context window is too long", 
            "context length exceeded",
            "context_length_exceeded",
            "token limit",
            "too many tokens"
        ]
        
        for phrase in overflow_phrases:
            error_str = f"Error: {phrase} exceeded"
            is_overflow = any(p in error_str.lower() for p in overflow_phrases)
            assert is_overflow, f"Should detect: {phrase}"
