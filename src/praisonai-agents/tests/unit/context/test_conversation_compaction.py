"""
Tests for intelligent conversation compaction functionality.
"""

import pytest
from unittest.mock import Mock

from praisonaiagents.context.conversation import (
    HybridConversationAnalyzer,
    IntelligentConversationCompactor,
    get_conversation_analyzer,
    get_conversation_compactor,
)
from praisonaiagents.context.protocols import ConversationContext
from praisonaiagents.context.optimizer import ConversationOptimizer
from praisonaiagents.context.models import OptimizerStrategy, OptimizationResult


class TestConversationAnalyzer:
    """Test conversation analysis functionality."""
    
    def test_rule_based_analysis(self):
        """Test rule-based conversation analysis."""
        analyzer = HybridConversationAnalyzer()
        
        messages = [
            {"role": "user", "content": "I need help building a website"},
            {"role": "assistant", "content": "I can help you build a website. What kind of site do you need?"},
            {"role": "user", "content": "I want to create an e-commerce site for selling books"},
            {"role": "assistant", "content": "Great! We'll need to implement user authentication, product catalog, and payment processing."},
            {"role": "user", "content": "Let's start with the user authentication"},
            {"role": "assistant", "content": "I'll help you implement user registration and login functionality."},
        ]
        
        context = analyzer.analyze_conversation(messages)
        
        assert isinstance(context, ConversationContext)
        assert context.original_message_count == len(messages)
        assert context.main_topic  # Should identify some topic
        assert context.conversation_tone in ["casual", "professional", "formal"]
    
    def test_extract_key_decisions(self):
        """Test extraction of key decisions from conversation."""
        analyzer = HybridConversationAnalyzer()
        
        messages = [
            {"role": "user", "content": "Should we use React or Vue?"},
            {"role": "assistant", "content": "Both are good choices. What's your experience?"},
            {"role": "user", "content": "I decided to go with React for this project"},
            {"role": "assistant", "content": "Good choice! Let's also use TypeScript for better type safety"},
        ]
        
        decisions = analyzer.extract_key_decisions(messages)
        
        assert len(decisions) > 0
        assert any("React" in decision for decision in decisions)
    
    def test_identify_main_topic(self):
        """Test main topic identification."""
        analyzer = HybridConversationAnalyzer()
        
        messages = [
            {"role": "user", "content": "Help me implement a REST API for my blog application"},
            {"role": "assistant", "content": "I'll help you create a REST API. What endpoints do you need?"},
        ]
        
        topic = analyzer.identify_main_topic(messages)
        
        assert topic
        assert "REST API" in topic or "blog" in topic or "API" in topic
    
    @staticmethod
    def _tool_and_image_conversation():
        def tool_call(call_id):
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }],
            }

        messages = [{"role": "user", "content": "please refactor the payment service to use async io"}]
        for i in range(3):
            messages.append(tool_call(str(i)))
            messages.append({"role": "tool", "tool_call_id": str(i), "content": "ok"})
            messages.append({"role": "assistant", "content": "still reading files"})
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "what does this screenshot show"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
        })
        return messages

    def test_tool_call_turns_do_not_become_none_text(self):
        """content=None on tool-call turns must not be read as the text "None"."""
        analyzer = HybridConversationAnalyzer()
        messages = self._tool_and_image_conversation()
        assert analyzer.identify_main_topic(messages) != "None"
        assert "None" not in analyzer._prepare_conversation_text(messages)

    def test_multimodal_content_uses_text_parts(self):
        """List content contributes its text parts, not a Python repr with image data."""
        analyzer = HybridConversationAnalyzer()
        text = analyzer._prepare_conversation_text(self._tool_and_image_conversation())
        assert "USER: what does this screenshot show" in text
        assert "base64" not in text
        assert "image_url" not in text

    def test_llm_analysis_fallback(self):
        """Test that LLM analysis falls back to rule-based when LLM fails."""
        # Mock LLM function that raises exception
        def failing_llm_fn(prompt, max_tokens=None):
            raise Exception("LLM service unavailable")
        
        analyzer = HybridConversationAnalyzer(llm_analyze_fn=failing_llm_fn)
        
        messages = [
            {"role": "user", "content": "I want to build a machine learning model"},
            {"role": "assistant", "content": "What type of ML model are you looking to build?"},
        ]
        
        # Should not raise exception and should return valid context
        context = analyzer.analyze_conversation(messages)
        
        assert isinstance(context, ConversationContext)
        assert context.main_topic


class TestConversationCompactor:
    """Test intelligent conversation compaction."""
    
    def test_conversation_compaction(self):
        """Test basic conversation compaction."""
        analyzer = HybridConversationAnalyzer()
        compactor = IntelligentConversationCompactor(analyzer)
        
        # Create a longer conversation
        messages = []
        for i in range(20):
            messages.append({"role": "user", "content": f"This is user message {i} with some content to make it longer and exceed token limits"})
            messages.append({"role": "assistant", "content": f"This is assistant response {i} providing helpful information and guidance"})
        
        # Compact to a much smaller target
        target_tokens = 200  # Very small target to force compaction
        
        result, context = compactor.compact_conversation(
            messages=messages,
            target_tokens=target_tokens,
            preserve_recent=3
        )
        
        # Should have fewer messages than original
        assert len(result) < len(messages)
        
        # Should have a summary message
        summary_messages = [m for m in result if m.get("_metadata", {}).get("is_conversation_summary")]
        assert len(summary_messages) >= 1
        
        # Context should have useful information
        assert isinstance(context, ConversationContext)
        assert context.original_message_count == len(messages)
    
    def test_no_compaction_needed(self):
        """Test when no compaction is needed."""
        analyzer = HybridConversationAnalyzer()
        compactor = IntelligentConversationCompactor(analyzer)
        
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        
        result, context = compactor.compact_conversation(
            messages=messages,
            target_tokens=10000,  # Large target
        )
        
        # Should return original messages unchanged
        assert result == messages
        assert context.original_message_count == len(messages)
    
    @staticmethod
    def _tool_heavy_conversation():
        messages = []
        for i in range(10):
            messages.append({"role": "user", "content": f"Look up record {i} and report its status in detail please"})
            messages.append({
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": f'{{"id": {i}}}'},
                }],
            })
            messages.append({"role": "tool", "tool_call_id": f"call_{i}", "content": f"record {i}: status ok " * 5})
            messages.append({"role": "assistant", "content": f"Record {i} is ok and needs no further action today"})
        return messages

    @staticmethod
    def _assert_no_orphaned_tool_results(result):
        for idx, msg in enumerate(result):
            if msg.get("role") == "tool":
                assert idx > 0
                prev = result[idx - 1]
                assert prev.get("role") in ("assistant", "tool")
                assert prev.get("role") == "tool" or prev.get("tool_calls")

    def test_compaction_does_not_orphan_tool_results(self):
        """The preserved tail must not start on a tool result whose call was compacted."""
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer())
        messages = self._tool_heavy_conversation()
        # The last 3 messages are [assistant(tool_calls), tool, assistant];
        # preserve_recent=2 would cut between the call and its result.
        result, _ = compactor.compact_conversation(
            messages=messages, target_tokens=300, preserve_recent=2
        )
        assert len(result) < len(messages)
        self._assert_no_orphaned_tool_results(result)

    @pytest.mark.parametrize("slice_from_end", [True, False], ids=["positive", "negative"])
    def test_compaction_preserves_recent_tool_exchange_with_llm_analysis(self, slice_from_end):
        analyze = Mock(return_value='{"main_topic": "Record lookup"}')
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer(llm_analyze_fn=analyze))
        messages = self._tool_heavy_conversation()

        preserve_recent = 2 if slice_from_end else 2 - len(messages)
        result, _ = compactor.compact_conversation(
            messages=messages, target_tokens=300, preserve_recent=preserve_recent
        )

        analyze.assert_called_once()
        assert len(result) < len(messages)
        assert result[-3:] == messages[-3:]

    @pytest.mark.parametrize(
        ("preserve_recent", "expected_start"), [(4, 1), (-1, 1), (-2, 2), (-5, 5), (-6, 5)]
    )
    def test_compaction_preserve_recent_slice_boundaries(self, preserve_recent, expected_start):
        analyze = Mock(return_value='{"main_topic": "Trip planning"}')
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer(llm_analyze_fn=analyze))
        messages = [
            {"role": "user", "content": "Trip details " * 800},
            {"role": "assistant", "content": "For how long?"},
            {"role": "user", "content": "Two weeks."},
            {"role": "assistant", "content": "Where?"},
            {"role": "user", "content": "Lisbon."},
        ]

        result, _ = compactor.compact_conversation(messages, target_tokens=300, preserve_recent=preserve_recent)

        analyze.assert_called_once()
        assert result[0]["role"] == "system"
        assert result[1:] == messages[expected_start:]

    def test_zero_preserve_recent_retains_legacy_emergency_tail(self):
        analyze = Mock(return_value='{"main_topic": "Trip planning"}')
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer(llm_analyze_fn=analyze))
        messages = [
            {"role": "user", "content": "Trip details " * 800},
            {"role": "assistant", "content": "Where?"},
            {"role": "user", "content": "Lisbon."},
        ]

        result, _ = compactor.compact_conversation(messages, target_tokens=300, preserve_recent=0)

        analyze.assert_not_called()
        assert result == messages[-2:]

    @pytest.mark.parametrize("legacy_tail_fits", [True, False], ids=["fits", "over_budget"])
    def test_joining_tool_exchange_does_not_trigger_new_emergency_truncation(self, legacy_tail_fits):
        from praisonaiagents.context.tokens import estimate_messages_tokens

        analyze = Mock(return_value='{"main_topic": "Configuration lookup"}')
        compactor = IntelligentConversationCompactor(
            HybridConversationAnalyzer(llm_analyze_fn=analyze), min_compaction_ratio=1.0
        )
        messages = [
            {"role": "system", "content": "Help the user inspect their project."},
            {"role": "user", "content": "Find the latest configuration."},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "config", "type": "function", "function": {
                    "name": "lookup", "arguments": '{"query": "' + "x" * 1000 + '"}',
                }},
            ]},
            {"role": "tool", "tool_call_id": "config", "content": "configuration.yaml"},
            {"role": "user", "content": "Use the file the lookup found."},
        ]
        legacy_tokens = estimate_messages_tokens(messages[:1]) + estimate_messages_tokens(messages[-2:])
        target_tokens = legacy_tokens + int(legacy_tail_fits)

        result, context = compactor.compact_conversation(messages, target_tokens, preserve_recent=2)

        if legacy_tail_fits:
            assert result == messages
            assert context.original_message_count == len(messages)
        else:
            assert result == [messages[0], messages[-1]]

    def test_joining_tool_exchange_preserves_legacy_summary_facts(self):
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer())
        messages = self._tool_heavy_conversation()
        first_result = messages[-2]
        first_result["content"] = "The first lookup found redwood.yaml."
        second_call = {"id": "last_secondary", "type": "function",
                       "function": {"name": "lookup", "arguments": "{}"}}
        messages[-3]["tool_calls"].append(second_call)
        messages.insert(-1, {"role": "tool", "tool_call_id": "last_secondary",
                             "content": "The second lookup found granite.yaml."})

        result, _ = compactor.compact_conversation(messages, target_tokens=500, preserve_recent=2)

        assert result[-4:] == messages[-4:]
        assert "redwood.yaml" in result[0]["content"]
        assert "granite.yaml" not in result[0]["content"]

    @pytest.mark.parametrize("include_older_user", [True, False], ids=["legacy_prefix", "all_recent"])
    def test_detached_recent_tool_result_is_not_summarized(self, include_older_user):
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer())
        older = [{"role": "user", "content": "Review the project notes. " * 200}]
        recent = [
            {"role": "tool", "content": "Detached report identifier " + "data " * 500},
            {"role": "user", "content": "What comes next?"},
        ]
        messages = (older if include_older_user else []) + recent

        result, context = compactor.compact_conversation(messages, target_tokens=200, preserve_recent=2)

        assert result[-1:] == recent[-1:]
        assert not any(message["role"] == "tool" for message in result)
        assert not context.tool_results_summary
        if not include_older_user:
            assert result == recent[-1:]

    def test_dropping_detached_result_does_not_bypass_legacy_emergency_budget(self):
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer())
        latest = {"role": "user", "content": "What comes next?"}
        messages = [
            {"role": "user", "content": "Review the project notes. " * 200},
            {
                "role": "assistant",
                "tool_calls": [{"id": "inventory", "function": {"name": "inspect"}}],
            },
            {"role": "tool", "tool_call_id": "inventory", "content": "Inventory reference"},
            {"role": "assistant", "content": "Inventory recorded."},
            {"role": "tool", "content": "Detached report details " * 200},
            latest,
        ]

        result, context = compactor.compact_conversation(messages, target_tokens=200, preserve_recent=2)

        assert result == [latest]
        assert not context.tool_results_summary

    def test_emergency_truncation_does_not_orphan_tool_results(self):
        """The emergency path must not keep a tool result without its call either."""
        compactor = IntelligentConversationCompactor(HybridConversationAnalyzer())
        messages = self._tool_heavy_conversation()
        messages.append({"role": "user", "content": "Now check record 10"})
        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_10", "type": "function",
                            "function": {"name": "lookup", "arguments": '{"id": 10}'}}],
        })
        messages.append({"role": "tool", "tool_call_id": "call_10", "content": "record 10: status ok"})
        messages.append({"role": "assistant", "content": "Record 10 is ok"})
        result, _ = compactor.compact_conversation(
            messages=messages, target_tokens=10, preserve_recent=5
        )
        self._assert_no_orphaned_tool_results(result)

    def test_min_compaction_ratio(self):
        """Test minimum compaction ratio enforcement."""
        analyzer = HybridConversationAnalyzer()
        compactor = IntelligentConversationCompactor(
            analyzer=analyzer,
            min_compaction_ratio=0.5  # Require 50% compression
        )
        
        # Small conversation that won't achieve 50% compression
        messages = [
            {"role": "user", "content": "Short question"},
            {"role": "assistant", "content": "Short answer"},
        ]
        
        result, _context = compactor.compact_conversation(
            messages=messages,
            target_tokens=50,  # Force compaction attempt
        )
        
        # Should return original if compression ratio too small
        # (depends on implementation details)
        assert len(result) <= len(messages)


class TestConversationOptimizer:
    """Test ConversationOptimizer integration."""
    
    def test_conversation_optimizer_basic(self):
        """Test basic conversation optimizer functionality."""
        optimizer = ConversationOptimizer(preserve_recent=2)
        
        messages = []
        for i in range(10):
            messages.append({"role": "user", "content": f"User message {i}" * 50})  # Make it long
            messages.append({"role": "assistant", "content": f"Assistant message {i}" * 50})
        
        target_tokens = 500  # Force optimization
        
        result, optimization_result = optimizer.optimize(messages, target_tokens)
        
        assert isinstance(optimization_result, OptimizationResult)
        assert optimization_result.strategy_used == OptimizerStrategy.CONVERSATION
        
        # Should have achieved some optimization
        assert len(result) <= len(messages)
    
    def test_conversation_optimizer_fallback(self):
        """Test fallback to summarization when conversation module not available."""
        # Create optimizer that will fail to load conversation module
        optimizer = ConversationOptimizer(preserve_recent=2)
        
        # Mock the analyzer to return None (simulating import failure)
        optimizer._get_analyzer = lambda: None
        optimizer._get_compactor = lambda: None
        
        messages = [
            {"role": "user", "content": "Test message" * 100},
            {"role": "assistant", "content": "Test response" * 100},
        ]
        
        result, optimization_result = optimizer.optimize(messages, target_tokens=100)
        
        # Should still work (fallback to summarization)
        assert isinstance(optimization_result, OptimizationResult)
        assert len(result) <= len(messages)


class TestFactoryFunctions:
    """Test factory functions."""
    
    def test_get_conversation_analyzer(self):
        """Test conversation analyzer factory."""
        # Test hybrid strategy
        analyzer = get_conversation_analyzer("hybrid")
        assert isinstance(analyzer, HybridConversationAnalyzer)
        
        # Test rule-based strategy  
        analyzer = get_conversation_analyzer("rule_based")
        assert isinstance(analyzer, HybridConversationAnalyzer)
        
        # Test with LLM function
        mock_llm = Mock()
        analyzer = get_conversation_analyzer("hybrid", llm_analyze_fn=mock_llm)
        assert analyzer.llm_analyze_fn == mock_llm
    
    def test_get_conversation_compactor(self):
        """Test conversation compactor factory."""
        analyzer = get_conversation_analyzer("hybrid")
        compactor = get_conversation_compactor(analyzer)
        
        assert isinstance(compactor, IntelligentConversationCompactor)
        assert compactor.analyzer == analyzer
    
    def test_invalid_strategy(self):
        """Test invalid strategy handling."""
        with pytest.raises(ValueError):
            get_conversation_analyzer("invalid_strategy")


class TestConversationContext:
    """Test ConversationContext functionality."""
    
    def test_conversation_context_summary_message(self):
        """Test conversion to summary message."""
        context = ConversationContext(
            main_topic="Building a website",
            current_goal="Implement user authentication",
            progress_summary="Discussed technology choices",
            key_decisions=["Use React framework", "Add TypeScript"],
            important_facts=["Need SSL certificates", "Database will be PostgreSQL"],
            action_items=["Set up development environment", "Create wireframes"],
            user_preferences=["Prefer minimal design", "Mobile-first approach"],
            tool_results_summary=["npm install completed successfully"],
            conversation_tone="professional",
            original_message_count=15,
            compacted_message_count=5,
        )
        
        summary_msg = context.to_summary_message()
        
        assert summary_msg["role"] == "system"
        assert "Building a website" in summary_msg["content"]
        assert "React framework" in summary_msg["content"]
        assert "SSL certificates" in summary_msg["content"]
        
        metadata = summary_msg["_metadata"]
        assert metadata["is_conversation_summary"] is True
        assert metadata["original_message_count"] == 15
        assert metadata["conversation_tone"] == "professional"


if __name__ == "__main__":
    pytest.main([__file__])

def test_whole_request_trimming_keeps_the_earlier_lookup_fact(monkeypatch):
    from praisonaiagents.agent.chat_mixin import ChatMixin
    from praisonaiagents.context import budgeter
    from praisonaiagents.context.manager import ContextManager
    from praisonaiagents.context.models import ContextConfig, OptimizerStrategy

    fact = "FIRST_LOOKUP_RESULT: redwood.yaml"
    latest = {"role": "user", "content": "Apply your plan to the files you just found."}
    messages = []
    for index in range(5):
        messages.extend([
            {"role": "user", "content": f"Old input {index} " + "older context details " * 95},
            {"role": "assistant", "content": f"Old response {index} " + "historic explanation " * 95},
        ])
    messages.extend([
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "first", "type": "function", "function": {"name": "lookup", "arguments": "query " * 90}},
            {"id": "second", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "first", "name": "lookup", "content": fact},
        {"role": "tool", "tool_call_id": "second", "name": "lookup", "content": "later file details " * 57},
        latest,
    ])
    manager = ContextManager(config=ContextConfig(
        strategy=OptimizerStrategy.CONVERSATION, compact_threshold=0, keep_recent_turns=2,
    ))
    manager._budget.history = 340
    monkeypatch.setattr(budgeter, "get_model_limit", lambda model: 500)

    class AgentFixture:
        name = "offline-fixture"
        llm = "synthetic"
        context_manager = manager
        _memory_instance = None
        _estimate_request_overhead_tokens = ChatMixin._estimate_request_overhead_tokens

    result, _ = ChatMixin._apply_context_management(
        AgentFixture(), messages, system_prompt="System rules " * 70,
    )
    assert result[-1] == latest
    assert any(fact in (message.get("content") or "") for message in result)
    assert all(message["role"] != "tool" for message in result)


def test_tight_tool_boundary_retains_results_with_successful_llm_analysis():
    analyze = Mock(return_value='{"main_topic": "File lookup"}')
    compactor = IntelligentConversationCompactor(HybridConversationAnalyzer(llm_analyze_fn=analyze))
    latest = {"role": "user", "content": "Use the file the lookup found."}
    fact = "The latest lookup found redwood.yaml."
    messages = [
        {"role": "user", "content": "Find the configuration used by this project."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "config", "type": "function", "function": {
                "name": "lookup", "arguments": '{"query": "' + "x" * 1000 + '"}',
            }},
        ]},
        {"role": "tool", "tool_call_id": "config", "name": "lookup", "content": fact},
        latest,
    ]
    result, context = compactor.compact_conversation(messages, target_tokens=180, preserve_recent=2)
    analyze.assert_called_once()
    assert fact in result[0]["content"]
    assert context.tool_results_summary == [f"lookup: {fact}"]
    assert result[-1] == latest
    assert all(message["role"] != "tool" for message in result)
