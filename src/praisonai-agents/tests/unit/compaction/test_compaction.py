"""
Unit tests for the Compaction module.

Tests cover:
- CompactionConfig settings
- CompactionStrategy enum
- CompactionResult properties
- ContextCompactor operations
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, Mock

from praisonaiagents.compaction.config import CompactionConfig
from praisonaiagents.compaction.strategy import CompactionStrategy
from praisonaiagents.compaction.result import CompactionResult
from praisonaiagents.compaction.compactor import ContextCompactor
from praisonaiagents.config.feature_configs import ExecutionConfig


# =============================================================================
# CompactionConfig Tests
# =============================================================================

class TestCompactionConfig:
    """Tests for CompactionConfig class."""
    
    def test_config_defaults(self):
        """Test default configuration."""
        config = CompactionConfig()
        
        assert config.enabled
        assert config.max_tokens == 8000
        assert config.target_tokens == 6000
        assert config.preserve_system
        assert config.preserve_recent == 5
    
    def test_config_custom(self):
        """Test custom configuration."""
        config = CompactionConfig(
            enabled=False,
            max_tokens=16000,
            preserve_recent=10
        )
        
        assert not config.enabled
        assert config.max_tokens == 16000
        assert config.preserve_recent == 10


# =============================================================================
# CompactionStrategy Tests
# =============================================================================

class TestCompactionStrategy:
    """Tests for CompactionStrategy enum."""
    
    def test_strategy_values(self):
        """Test strategy enum values."""
        assert CompactionStrategy.TRUNCATE.value == "truncate"
        assert CompactionStrategy.SUMMARIZE.value == "summarize"
        assert CompactionStrategy.SLIDING.value == "sliding"
        assert CompactionStrategy.SMART.value == "smart"
        assert CompactionStrategy.LLM_SUMMARIZE.value == "llm_summarize"
    
    def test_strategy_from_string(self):
        """Test creating strategy from string."""
        strategy = CompactionStrategy("truncate")
        assert strategy == CompactionStrategy.TRUNCATE

    @pytest.mark.parametrize("policy_value,expected", [
        ("truncate", CompactionStrategy.TRUNCATE),
        ("summarise", CompactionStrategy.SUMMARIZE),
        ("drop_oldest_tools", CompactionStrategy.PRUNE),
        ("sliding_window", CompactionStrategy.SLIDING),
    ])
    def test_from_policy_value_known(self, policy_value, expected):
        """Every known policy strategy maps to the correct compactor strategy."""
        assert CompactionStrategy.from_policy_value(policy_value) == expected

    def test_from_policy_value_unknown_falls_back_to_prune(self):
        """Unknown policy values fall back to PRUNE."""
        assert CompactionStrategy.from_policy_value("does_not_exist") == CompactionStrategy.PRUNE
        assert CompactionStrategy.from_policy_value("") == CompactionStrategy.PRUNE


# =============================================================================
# CompactionResult Tests
# =============================================================================

class TestCompactionResult:
    """Tests for CompactionResult class."""
    
    def test_result_creation(self):
        """Test creating a result."""
        result = CompactionResult(
            original_tokens=10000,
            compacted_tokens=6000,
            messages_removed=5,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        
        assert result.original_tokens == 10000
        assert result.compacted_tokens == 6000
    
    def test_result_tokens_saved(self):
        """Test tokens saved calculation."""
        result = CompactionResult(
            original_tokens=10000,
            compacted_tokens=6000,
            messages_removed=5,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        
        assert result.tokens_saved == 4000
    
    def test_result_compression_ratio(self):
        """Test compression ratio calculation."""
        result = CompactionResult(
            original_tokens=10000,
            compacted_tokens=5000,
            messages_removed=5,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        
        assert result.compression_ratio == 0.5
    
    def test_result_was_compacted(self):
        """Test was_compacted property."""
        result = CompactionResult(
            original_tokens=10000,
            compacted_tokens=6000,
            messages_removed=5,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        
        assert result.was_compacted
    
    def test_result_not_compacted(self):
        """Test when not compacted."""
        result = CompactionResult(
            original_tokens=5000,
            compacted_tokens=5000,
            messages_removed=0,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        
        assert not result.was_compacted
    
    def test_result_to_dict(self):
        """Test result serialization."""
        result = CompactionResult(
            original_tokens=10000,
            compacted_tokens=6000,
            messages_removed=5,
            messages_kept=10,
            strategy_used=CompactionStrategy.TRUNCATE
        )
        data = result.to_dict()
        
        assert data["original_tokens"] == 10000
        assert data["tokens_saved"] == 4000
        assert data["strategy_used"] == "truncate"


# =============================================================================
# ContextCompactor Tests
# =============================================================================

class TestContextCompactor:
    """Tests for ContextCompactor class."""
    
    @pytest.fixture
    def compactor(self):
        """Create a test compactor."""
        return ContextCompactor(max_tokens=100, preserve_recent=2)
    
    @pytest.fixture
    def messages(self):
        """Create test messages."""
        return [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "assistant", "content": "I'm doing well, thank you!"},
            {"role": "user", "content": "What's the weather like?"},
            {"role": "assistant", "content": "I don't have access to weather data."},
        ]
    
    def test_compactor_creation(self, compactor):
        """Test creating a compactor."""
        assert compactor.max_tokens == 100
        assert compactor.preserve_recent == 2
    
    def test_compactor_estimate_tokens(self, compactor):
        """Test token estimation."""
        text = "Hello world"  # 11 chars
        tokens = compactor.estimate_tokens(text)
        
        assert tokens == 2  # 11 // 4
    
    def test_compactor_count_message_tokens(self, compactor):
        """Test message token counting."""
        message = {"role": "user", "content": "Hello world"}
        tokens = compactor.count_message_tokens(message)
        
        assert tokens == 2
    
    def test_compactor_count_total_tokens(self, compactor, messages):
        """Test total token counting."""
        tokens = compactor.count_total_tokens(messages)
        
        assert tokens > 0
    
    def test_compactor_needs_compaction_true(self):
        """Test needs_compaction when over limit."""
        # Create compactor with very low limit
        compactor = ContextCompactor(max_tokens=10, preserve_recent=2)
        messages = [
            {"role": "user", "content": "This is a very long message that should exceed the token limit."},
            {"role": "assistant", "content": "This is another long response that adds more tokens."},
        ]
        
        needs = compactor.needs_compaction(messages)
        
        assert needs
    
    def test_compactor_needs_compaction_false(self):
        """Test needs_compaction when under limit."""
        compactor = ContextCompactor(max_tokens=10000)
        messages = [{"role": "user", "content": "Hi"}]
        
        needs = compactor.needs_compaction(messages)
        
        assert not needs
    
    def test_compactor_compact_not_needed(self):
        """Test compact when not needed."""
        compactor = ContextCompactor(max_tokens=10000)
        messages = [{"role": "user", "content": "Hi"}]
        
        compacted, result = compactor.compact(messages)
        
        assert len(compacted) == len(messages)
        assert not result.was_compacted
    
    def test_compactor_compact_truncate(self):
        """Test truncate strategy."""
        compactor = ContextCompactor(max_tokens=10, preserve_recent=1)
        compactor.strategy = CompactionStrategy.TRUNCATE
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "This is a very long message that should exceed the token limit."},
            {"role": "assistant", "content": "This is another long response."},
            {"role": "user", "content": "More content here."},
        ]
        
        compacted, result = compactor.compact(messages)
        
        assert len(compacted) < len(messages)
        assert result.was_compacted
        assert result.strategy_used == CompactionStrategy.TRUNCATE

    def test_truncate_does_not_infinite_loop_on_system_only_overflow(self):
        """System-only messages over budget must not hang truncation."""
        compactor = ContextCompactor(max_tokens=10, target_tokens=5, preserve_recent=0)
        messages = [
            {"role": "system", "content": "x" * 200},
            {"role": "system", "content": "y" * 200},
        ]

        result = compactor._truncate(messages)

        assert len(result) == 2
        assert compactor.count_total_tokens(result) > compactor.target_tokens
    
    def test_compactor_compact_sliding(self, compactor, messages):
        """Test sliding window strategy."""
        compactor.strategy = CompactionStrategy.SLIDING
        
        compacted, result = compactor.compact(messages)
        
        assert result.strategy_used == CompactionStrategy.SLIDING
    
    def test_compactor_compact_summarize(self, compactor, messages):
        """Test summarize strategy."""
        compactor.strategy = CompactionStrategy.SUMMARIZE
        
        compacted, result = compactor.compact(messages)
        
        assert result.strategy_used == CompactionStrategy.SUMMARIZE

    def test_compaction_result_summary_populated(self):
        """Regression (#3062): summarize strategies must surface the summary text.

        Previously ``CompactionResult.summary`` was always ``""``, so the
        distilled summary never reached hooks/persisters and was lost on exit.
        """
        compactor = ContextCompactor(max_tokens=10, preserve_recent=1)
        compactor.strategy = CompactionStrategy.SUMMARIZE
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First user message with lots of content here."},
            {"role": "assistant", "content": "First assistant reply also fairly long."},
            {"role": "user", "content": "Second user message adding more context."},
            {"role": "assistant", "content": "Second assistant reply wrapping things up."},
        ]

        compacted, result = compactor.compact(messages)

        # A summary system message was injected AND its text is on the result.
        summary_msgs = [
            m for m in compacted
            if m.get("role") == "system"
            and isinstance(m.get("content"), str)
            and "summary" in m["content"].lower()
        ]
        assert summary_msgs, "expected an injected summary message"
        assert result.summary
        assert result.summary == summary_msgs[-1]["content"]
    
    def test_compactor_compact_smart(self, compactor, messages):
        """Test smart strategy."""
        compactor.strategy = CompactionStrategy.SMART
        
        compacted, result = compactor.compact(messages)
        
        assert result.strategy_used == CompactionStrategy.SMART
    
    def test_compactor_preserves_system(self, compactor, messages):
        """Test that system messages are preserved."""
        compacted, _ = compactor.compact(messages)
        
        system_msgs = [m for m in compacted if m.get("role") == "system"]
        assert len(system_msgs) >= 1
    
    def test_compactor_preserves_recent(self, compactor, messages):
        """Test that recent messages are preserved."""
        compacted, _ = compactor.compact(messages)
        
        # Should have at least preserve_recent messages
        non_system = [m for m in compacted if m.get("role") != "system"]
        assert len(non_system) >= min(compactor.preserve_recent, len(messages) - 1)
    
    def test_compactor_get_stats(self, compactor, messages):
        """Test get_stats method."""
        stats = compactor.get_stats(messages)
        
        assert "message_count" in stats
        assert "total_tokens" in stats
        assert "needs_compaction" in stats
        assert stats["message_count"] == len(messages)
    
    def test_compactor_multipart_content(self, compactor):
        """Test handling multipart content."""
        message = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "World"}
            ]
        }
        
        tokens = compactor.count_message_tokens(message)
        
        assert tokens > 0
    
    @pytest.mark.parametrize("image_type", ["image_url", "image"])
    @pytest.mark.parametrize("payload", ["AAAA", "AAAA" * 10_000])
    def test_compactor_counts_inline_images_against_budget(self, image_type, payload):
        from praisonaiagents.context.store import ContextStoreImpl
        from praisonaiagents.context.tokens import estimate_message_tokens

        image = (
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{payload}"}}
            if image_type == "image_url"
            else {"type": "image", "source": {"type": "base64", "data": payload}}
        )
        compactor = ContextCompactor(max_tokens=120, preserve_recent=1)
        text_only = {"role": "user", "content": [{"type": "text", "text": "Screenshot"}]}
        with_image = {"role": "user", "content": [*text_only["content"], image]}
        context_image_tokens = estimate_message_tokens(with_image) - estimate_message_tokens(text_only)
        compacted_image_tokens = compactor.count_message_tokens(with_image) - compactor.count_message_tokens(text_only)
        store = ContextStoreImpl()
        for agent_id, message in (("text", text_only), ("image", with_image)):
            mutator = store.get_mutator(agent_id)
            mutator.append(message)
            mutator.commit()
        store_image_tokens = store.get_view("image").get_token_count() - store.get_view("text").get_token_count()
        assert compacted_image_tokens == context_image_tokens == store_image_tokens == 85
        assert not compactor.needs_compaction([with_image])
        assert compactor.needs_compaction([with_image, with_image])

    def test_compactor_llm_summarize_sync_no_function(self):
        """Test LLM_SUMMARIZE strategy without LLM function (sync fallback)."""
        compactor = ContextCompactor(max_tokens=10, preserve_recent=1)
        compactor.strategy = CompactionStrategy.LLM_SUMMARIZE
        # No llm_summarize_fn provided - should fallback to naive summarization
        
        messages = [
            {"role": "user", "content": "This is a very long message that should exceed the token limit."},
            {"role": "assistant", "content": "This is another long response."},
            {"role": "user", "content": "More content here."},
        ]
        
        compacted, result = compactor.compact(messages)
        
        # Should fallback to naive summarization 
        assert result.strategy_used == CompactionStrategy.LLM_SUMMARIZE
        assert len(compacted) < len(messages)
    
    @pytest.mark.asyncio
    async def test_compactor_llm_summarize_async_with_function(self):
        """Test LLM_SUMMARIZE strategy with async LLM function."""
        # Mock LLM function
        mock_llm_fn = AsyncMock(return_value="This is a test summary of the conversation.")
        
        compactor = ContextCompactor(
            max_tokens=10, 
            preserve_recent=1,
            llm_summarize_fn=mock_llm_fn
        )
        compactor.strategy = CompactionStrategy.LLM_SUMMARIZE
        
        messages = [
            {"role": "user", "content": "This is a very long message that should exceed the token limit."},
            {"role": "assistant", "content": "This is another long response."},
            {"role": "user", "content": "More content here."},
        ]
        
        compacted, result = await compactor.compact_async(messages)
        
        assert result.strategy_used == CompactionStrategy.LLM_SUMMARIZE
        assert len(compacted) < len(messages)
        
        # Check that LLM function was called
        mock_llm_fn.assert_called_once()
        
        # Check that summary was added
        summary_msgs = [m for m in compacted if m.get("_llm_generated")]
        assert len(summary_msgs) == 1
        assert "This is a test summary" in summary_msgs[0]["content"]
    
    @pytest.mark.asyncio
    async def test_compactor_async_summary_omits_image_payloads(self):
        summarize = AsyncMock(return_value="Screenshot discussed.")
        compactor = ContextCompactor(
            max_tokens=120, preserve_recent=1, strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarize,
        )
        old_image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,older-payload"}}
        new_image = {"type": "image", "source": {"type": "base64", "data": "newer-payload"}}
        older = {"role": "user", "content": [{"type": "text", "text": "Compare the headers"}, old_image]}
        recent = {"role": "user", "content": [new_image]}

        compacted, _ = await compactor.compact_async([older, recent])

        summarize.assert_awaited_once()
        summary_input = summarize.await_args.args[0]
        assert "Compare the headers" in summary_input
        assert "[inline image]" in summary_input
        assert "older-payload" not in summary_input
        assert older["content"][-1] is old_image
        assert compacted[-1] is recent

    @pytest.mark.asyncio
    async def test_compactor_llm_summarize_async_failure_fallback(self):
        """Test LLM_SUMMARIZE strategy with failing LLM function."""
        # Mock LLM function that fails
        mock_llm_fn = AsyncMock(side_effect=Exception("LLM API failure"))
        
        compactor = ContextCompactor(
            max_tokens=10, 
            preserve_recent=1,
            llm_summarize_fn=mock_llm_fn
        )
        compactor.strategy = CompactionStrategy.LLM_SUMMARIZE
        
        messages = [
            {"role": "user", "content": "This is a very long message that should exceed the token limit."},
            {"role": "assistant", "content": "This is another long response."},
        ]
        
        compacted, result = await compactor.compact_async(messages)
        
        # Should fallback to naive summarization and not crash
        assert result.strategy_used == CompactionStrategy.LLM_SUMMARIZE
        assert len(compacted) <= len(messages)
        
        # Check that a fallback summary was added 
        fallback_msgs = [m for m in compacted if m.get("_fallback")]
        assert len(fallback_msgs) <= 1  # May have fallback summary
    
    def test_compactor_format_messages_for_summary(self):
        """_format_messages_for_summary delegates to the injected formatter."""
        class _Formatter:
            def format_for_summary(self, messages):
                lines = []
                for i, m in enumerate(messages, 1):
                    role = m.get("role")
                    if m.get("tool_calls"):
                        names = ", ".join(
                            tc["function"]["name"] for tc in m["tool_calls"]
                        )
                        lines.append(f"{i}. {role}: Called tools: {names}")
                    elif role == "tool":
                        lines.append(f"{i}. tool {m.get('tool_call_id')}: {m.get('content')}")
                    else:
                        lines.append(f"{i}. {role}: {m.get('content')}")
                return "\n".join(lines)

        compactor = ContextCompactor(message_formatter=_Formatter())
        
        messages = [
            {"role": "user", "content": "Hello, how are you?"},
            {
                "role": "assistant", 
                "content": "I'm doing well!",
                "tool_calls": [{"function": {"name": "weather_tool"}}]
            },
            {"role": "tool", "tool_call_id": "123", "content": "Weather is sunny"},
            {"role": "user", "content": "Great!"},
        ]
        
        formatted = compactor._format_messages_for_summary(messages)
        
        assert "1. user: Hello, how are you?" in formatted
        assert "2. assistant: Called tools: weather_tool" in formatted
        assert "tool 123" in formatted
        assert "4. user: Great!" in formatted


# =============================================================================
# ExecutionConfig Tests for compaction_strategy
# =============================================================================

class TestExecutionConfigCompactionStrategy:
    """Tests for ExecutionConfig.compaction_strategy field."""
    
    def test_compaction_strategy_default(self):
        """Test that compaction_strategy defaults to None."""
        config = ExecutionConfig()
        assert config.compaction_strategy is None
    
    def test_compaction_strategy_set_enum(self):
        """Test setting compaction_strategy with enum value."""
        config = ExecutionConfig(compaction_strategy=CompactionStrategy.LLM_SUMMARIZE)
        assert config.compaction_strategy == CompactionStrategy.LLM_SUMMARIZE
    
    def test_compaction_strategy_to_dict_none(self):
        """Test to_dict with None compaction_strategy."""
        config = ExecutionConfig()
        data = config.to_dict()
        assert data["compaction_strategy"] is None
    
    def test_compaction_strategy_to_dict_enum(self):
        """Test to_dict with enum compaction_strategy."""
        config = ExecutionConfig(compaction_strategy=CompactionStrategy.LLM_SUMMARIZE)
        data = config.to_dict()
        assert data["compaction_strategy"] == "llm_summarize"
    
    def test_compaction_strategy_serialization_safety(self):
        """Test that serialization handles edge cases safely."""
        config = ExecutionConfig()
        
        # Test with None strategy
        assert config.compaction_strategy is None
        data = config.to_dict()
        assert data["compaction_strategy"] is None
        
        # Test with enum strategy
        config.compaction_strategy = CompactionStrategy.TRUNCATE
        data = config.to_dict()
        assert data["compaction_strategy"] == "truncate"


class TestCompactionSummaryDurability:
    """Issue #3062: the populated summary flows into durable session resume.

    The persist + resume machinery already exists (Issue #2741); the missing
    link was ``CompactionResult.summary`` being empty. These tests exercise the
    full compactor -> checkpoint -> resume path end-to-end.
    """

    def _persist(self, store, session_id, result):
        # Mirror Agent._persist_compaction_checkpoint's guarded contract.
        summary = getattr(result, "summary", "") or ""
        if summary.strip():
            store.append_compaction_checkpoint(session_id, summary)

    def test_summary_persisted_and_reloaded_on_resume(self):
        import tempfile
        from praisonaiagents.session.store import DefaultSessionStore

        compactor = ContextCompactor(max_tokens=10, preserve_recent=1)
        compactor.strategy = CompactionStrategy.SUMMARIZE
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "First user message with lots of content here."},
            {"role": "assistant", "content": "First assistant reply also fairly long."},
            {"role": "user", "content": "Second user message adding more context."},
            {"role": "assistant", "content": "Second assistant reply wrapping things up."},
        ]

        _, result = compactor.compact(messages)
        assert result.summary  # regression: no longer empty

        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            store.add_user_message("s1", "old turn")
            self._persist(store, "s1", result)
            store.add_user_message("s1", "new turn")

            # Fresh instance simulates a restarted process.
            resumed = DefaultSessionStore(session_dir=tmpdir)
            working = resumed.get_working_history("s1")
            assert working[0]["role"] == "system"
            assert working[0]["content"] == result.summary
            assert working[-1]["content"] == "new turn"

    @pytest.mark.parametrize("method", ["chat", "achat"])
    @pytest.mark.parametrize("history_limit", [None, 32])
    def test_resumed_agent_sees_retained_turns(self, tmp_path, monkeypatch, method, history_limit):
        from openai.types.chat import ChatCompletion

        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.context.policy import ContextCompactionPolicy
        from praisonaiagents.session import store

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setattr(store, "_default_store", None)
        transcript = store.get_default_session_store()
        for i in range(10):
            # One older turn exceeds the 2,500-token budget even in the limited
            # view. The retained tool exchange and the next request stay short.
            text = f"user {i}" + (" red" * 3200 if i == 8 else "")
            transcript.add_user_message("conversation", text)
            if i == 8:
                transcript.add_message("conversation", "system", "Keep citing source A.")
            transcript.add_assistant_message("conversation", f"assistant {i}")

        transcript.add_user_message("conversation", "use the tool")
        call = {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        transcript.add_message("conversation", "assistant", "", tool_calls=[call])
        transcript.add_message("conversation", "tool", "tool output", tool_call_id="c1")
        transcript.add_assistant_message("conversation", "found it")
        requests = []

        def complete(**kwargs):
            requests.append(kwargs["messages"])
            return ChatCompletion(
                id="fixture", created=1, model="gpt-4", object="chat.completion",
                choices=[{"index": 0, "message": {"role": "assistant", "content": "answer"},
                          "finish_reason": "stop"}],
            )

        responses = "openai.resources.chat.completions"
        monkeypatch.setattr(f"{responses}.Completions.create", Mock(side_effect=complete))
        monkeypatch.setattr(f"{responses}.AsyncCompletions.create", AsyncMock(side_effect=complete))
        policy = ContextCompactionPolicy(strategy="summarise", trigger_at=.6,
                                         target_utilization=.35, preserve_last_n_turns=3)
        for prompt in ("compact this turn", "next turn"):
            monkeypatch.setattr(store, "_default_store", None)  # reopen the persisted session
            agent = Agent(name="reader", instructions="Runtime prompt only.", model="gpt-4", api_key="test", output="silent",
                          memory=MemoryConfig(session_id="conversation", history=bool(history_limit), history_limit=history_limit),
                          execution=ExecutionConfig(context_compaction=policy, max_context_tokens=2500))
            answer = getattr(agent, method)(prompt, stream=False)
            assert (asyncio.run(answer) if method == "achat" else answer) == "answer"

        def working_input(messages):
            start = next(i for i, m in enumerate(messages) if m["role"] == "system"
                         and m["content"].startswith("[Previous conversation summary]"))
            return messages[start:]

        instruction = {"role": "system", "content": "Keep citing source A."}
        for messages in requests:
            assert messages.count(instruction) == 1
            assert messages.index(instruction) < messages.index(working_input(messages)[0])
        stored = store.get_default_session_store().get_working_history("conversation")
        assert stored[0] == instruction
        assert not any("Runtime prompt only." in (m.get("content") or "") for m in stored)
        compacted = working_input(requests[0])
        # The nominal three-message tail starts with a tool result. The compactor
        # also kept its originating assistant call, and resume must keep both.
        assert [m["role"] for m in compacted] == ["system", "assistant", "tool", "assistant", "user"]
        assert compacted[1]["tool_calls"] == [call]
        assert compacted[2]["tool_call_id"] == "c1"
        assert working_input(requests[1]) == compacted + [
            {"role": "assistant", "content": "answer"}, {"role": "user", "content": "next turn"},
        ]

    @pytest.mark.parametrize("method", ["chat", "achat"])
    def test_repeated_compactions_advance_one_bounded_checkpoint(self, tmp_path, monkeypatch, method):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.context.policy import ContextCompactionPolicy
        from praisonaiagents.session import store

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setattr(store, "_default_store", None)
        transcript = store.get_default_session_store()
        transcript.add_user_message("conversation", "First task fact")
        prior = "Project A. " + "Earlier activity. " * 9 + "Critical budget decision."
        transcript.append_compaction_checkpoint("conversation", prior)
        for i in range(6):
            transcript.add_user_message("conversation", f"Fact {i}: " + "first activity " * 200)

        policy = ContextCompactionPolicy(strategy="summarise", trigger_at=.18,
                                         target_utilization=.15, preserve_last_n_turns=1)
        # The full recap and recent turn fit with either token counter, while
        # the pre-compaction history still exceeds this limit on each turn.
        compactor = ContextCompactor(max_tokens=900)
        agent = Agent(name="reader", instructions="A test agent.", llm="openai/gpt-4",
                      api_key="test", output="silent", memory=MemoryConfig(session_id="conversation"),
                      execution=ExecutionConfig(context_compaction=policy, max_context_tokens=compactor.max_tokens))
        monkeypatch.setattr(agent.llm_instance, "get_response", Mock(return_value="answer"))
        monkeypatch.setattr(agent.llm_instance, "get_response_async", AsyncMock(return_value="answer"))

        cursors = [1]
        for i in range(6):
            answer = getattr(agent, method)(f"Next fact {i}:" + " abc" * 400, stream=False)
            assert (asyncio.run(answer) if method == "achat" else answer) == "answer"
            checkpoint = transcript.get_session("conversation").last_compaction
            cursors.append(checkpoint.message_index)
            assert prior in checkpoint.summary
            resumed = transcript.get_working_history("conversation")
            assert compactor.count_total_tokens(resumed) <= compactor.max_tokens

        assert all(next_cursor > cursor for cursor, next_cursor in zip(cursors, cursors[1:])), cursors
        assert len(transcript.get_working_history("conversation")) < 5

    @pytest.mark.asyncio
    async def test_async_agent_retries_a_checkpoint_after_over_budget(self, tmp_path, monkeypatch):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.context.policy import ContextCompactionPolicy
        from praisonaiagents.session import store

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setattr(store, "_default_store", None)
        transcript = store.get_default_session_store()
        transcript.add_user_message("conversation", "First task fact")
        transcript.append_compaction_checkpoint("conversation", "Prior deadline is Friday.")
        source = "Retain this decision. " + "first activity " * 500
        transcript.add_user_message("conversation", source)
        prior = transcript.get_session("conversation").last_compaction
        policy = ContextCompactionPolicy(strategy="summarise", trigger_at=.18,
                                         target_utilization=.15, preserve_last_n_turns=1)
        agent = Agent(name="reader", instructions="A test agent.", llm="openai/gpt-4",
                      api_key="test", output="silent", memory=MemoryConfig(session_id="conversation"),
                      execution=ExecutionConfig(context_compaction=policy, max_context_tokens=750))
        respond = AsyncMock(return_value="answer")
        monkeypatch.setattr(agent.llm_instance, "get_response_async", respond)

        assert await agent.achat("Oversized request: " + " abc" * 1200, stream=False) == "answer"
        assert transcript.get_session("conversation").last_compaction == prior
        assert source not in [row["content"] for row in respond.await_args.kwargs["chat_history"]]
        assert source in [row["content"] for row in agent.chat_history]

        assert await agent.achat("A short follow up?", stream=False) == "answer"
        checkpoint = transcript.get_session("conversation").last_compaction
        assert checkpoint.message_index > prior.message_index
        assert "Prior deadline is Friday." in checkpoint.summary
        assert "Retain this decision." in checkpoint.summary
        assert source not in [row["content"] for row in agent.chat_history]

    @pytest.mark.parametrize("case", ["fits", "declined", "declined_existing"])
    @pytest.mark.asyncio
    async def test_async_agent_keeps_replayed_tools(self, tmp_path, monkeypatch, case):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.agent.durable import DurableRunContext
        from praisonaiagents.context.policy import ContextCompactionPolicy
        from praisonaiagents.runtime import RunJournal
        from praisonaiagents.session import store

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setattr(store, "_default_store", None)
        transcript = store.get_default_session_store()
        over_budget = case != "fits"
        source = "Earlier question" + (" first activity" * 500 if over_budget else "")
        transcript.add_user_message("conversation", source)
        transcript.add_assistant_message("conversation", "First answer")
        if over_budget:
            transcript.add_user_message("conversation", "An old detail")
            transcript.add_assistant_message("conversation", "Another old detail")
        result = {"role": "tool", "tool_call_id": "call-1", "content": '"found it"'}
        if case == "declined_existing":
            call = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            transcript.add_message("conversation", "assistant", "", tool_calls=[call])
            transcript.add_message("conversation", "tool", result["content"], tool_call_id="call-1")
        prompt = "Resume the lookup" + (" abc" * 1200 if over_budget else "")
        path = str(tmp_path / "journal.db")
        journal = RunJournal(path)
        journal.open_run("run-1", task=prompt)
        original = DurableRunContext(journal, "run-1", replaying=False)
        original.wrap_sync(Mock(return_value="found it"))("lookup", {}, tool_call_id="call-1")
        journal.close()
        policy = ContextCompactionPolicy(strategy="summarise", trigger_at=.18,
                                         target_utilization=.15, preserve_last_n_turns=3)
        agent = Agent(name="reader", instructions="A test agent.", llm="openai/gpt-4",
                      api_key="test", output="silent", memory=MemoryConfig(session_id="conversation"),
                      execution=ExecutionConfig(context_compaction=policy, max_context_tokens=750, durable=True,
                                                journal_path=path, resume_run_id="run-1"))
        respond = AsyncMock(return_value="answer")
        monkeypatch.setattr(agent.llm_instance, "get_response_async", respond)

        assert await agent.achat(prompt, stream=False) == "answer"
        history = respond.await_args.kwargs["chat_history"]
        assert history.count(result) == 1
        assert transcript.get_session("conversation").last_compaction is None
        if over_budget:
            assert source not in [row["content"] for row in history]
            assert source in [row["content"] for row in agent.chat_history]
            assert transcript.get_working_history("conversation").count(result) == 1

        assert await agent.achat("What did you find?", stream=False) == "answer"
        history = respond.await_args.kwargs["chat_history"]
        if case == "declined_existing":
            history = [row.to_llm_message() for row in transcript.get_session("conversation").messages]
        assert history.count(result) == 1
        assert sum(call["id"] == "call-1" for row in history for call in row.get("tool_calls", [])) == 1

    @pytest.mark.parametrize("strategy", ["truncate", "sliding_window"])
    @pytest.mark.asyncio
    async def test_async_non_summarizing_policy_still_shrinks_bound_history(self, tmp_path, monkeypatch, strategy):
        from praisonaiagents import Agent, MemoryConfig
        from praisonaiagents.context.policy import ContextCompactionPolicy
        from praisonaiagents.session import store

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        monkeypatch.setattr(store, "_default_store", None)
        transcript = store.get_default_session_store()
        old = "An old turn. " + "first activity " * 500
        transcript.add_user_message("conversation", old)
        policy = ContextCompactionPolicy(strategy=strategy, trigger_at=.18,
                                         target_utilization=.15, preserve_last_n_turns=1)
        agent = Agent(name="reader", instructions="A test agent.", llm="openai/gpt-4",
                      api_key="test", output="silent", memory=MemoryConfig(session_id="conversation"),
                      execution=ExecutionConfig(context_compaction=policy, max_context_tokens=750))
        respond = AsyncMock(return_value="answer")
        monkeypatch.setattr(agent.llm_instance, "get_response_async", respond)

        assert await agent.achat("A new request", stream=False) == "answer"
        assert old not in [row["content"] for row in respond.await_args.kwargs["chat_history"]]
        assert old not in [row["content"] for row in agent.chat_history]
        assert transcript.get_session("conversation").last_compaction is None

    def test_custom_store_keeps_its_original_append_signature(self, tmp_path):
        from types import SimpleNamespace
        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.session.store import DefaultSessionStore

        class CustomStore(DefaultSessionStore):
            def append_compaction_checkpoint(self, session_id, summary, *, tokens_before, tokens_after):
                self.saved = session_id, summary

        store = CustomStore(session_dir=str(tmp_path))
        owner = SimpleNamespace(_session_store=store, _session_id="s")
        ChatMixin._persist_compaction_checkpoint(owner, SimpleNamespace(summary="recap"), [], [])
        assert store.saved == ("s", "recap")

    def test_truncation_does_not_advance_a_preserved_checkpoint(self, tmp_path):
        from types import SimpleNamespace

        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path))
        store.add_user_message("s", "first")
        prior = "[Previous conversation summary]\nfirst recap"
        store.append_compaction_checkpoint("s", prior)
        store.add_user_message("s", "Not summarized yet. " * 100)
        store.add_assistant_message("s", "latest")
        messages, view = store._working_history_view("s")
        captured = ("s", view, view.checkpoint)
        owner = SimpleNamespace(_session_store=store, _session_id="s", _compaction_view=captured)
        compacted, result = ContextCompactor(max_tokens=40, preserve_recent=1).compact(messages)
        assert len(compacted) < len(messages)
        ChatMixin._persist_compaction_checkpoint(owner, result, messages, compacted, captured)
        assert store.get_working_history("s") == messages

    def test_checkpoint_keeps_previous_recap_and_tail_when_over_budget(self, tmp_path):
        from types import SimpleNamespace

        from praisonaiagents.agent.chat_mixin import ChatMixin
        from praisonaiagents.session.store import DefaultSessionStore

        store = DefaultSessionStore(session_dir=str(tmp_path))
        store.add_user_message("s", "first turn")
        store.append_compaction_checkpoint("s", "Old detail. " * 40 + "Prior deadline is Friday.")
        store.add_user_message("s", "New detail. " * 70 + "Retain this pending decision.")
        store.add_assistant_message("s", "latest")
        before = store.get_session("s").to_dict()
        messages, view = store._working_history_view("s")
        captured = ("s", view, view.checkpoint)
        owner = SimpleNamespace(_session_store=store, _session_id="s", _compaction_view=captured)
        compactor = ContextCompactor(max_tokens=100, preserve_recent=1, strategy=CompactionStrategy.SUMMARIZE)
        compacted, result = compactor.compact(messages)
        assert result.summary and result.compacted_tokens > compactor.max_tokens
        ChatMixin._persist_compaction_checkpoint(owner, result, messages, compacted, captured, compactor)
        assert store.get_session("s").to_dict() == before
        assert store.get_working_history("s") == messages

    def test_disabled_is_noop(self):
        """No session store bound -> nothing persisted, behaviour unchanged."""
        import tempfile
        from praisonaiagents.session.store import DefaultSessionStore

        compactor = ContextCompactor(max_tokens=10000)
        messages = [{"role": "user", "content": "short"}]
        _, result = compactor.compact(messages)

        with tempfile.TemporaryDirectory() as tmpdir:
            store = DefaultSessionStore(session_dir=tmpdir)
            store.add_user_message("s1", "a")
            self._persist(store, "s1", result)  # empty summary -> no-op
            session = store.get_session("s1")
            assert session.last_compaction is None

    def test_reused_compactor_does_not_leak_prior_summary(self):
        """A stale ``_previous_summary`` must NOT surface on a later non-
        summarizing pass (Issue #3062 review): otherwise a reused compactor
        would persist an outdated checkpoint and drop intervening turns on
        resume. Extraction only reflects the summary of the *current* pass.
        """
        compactor = ContextCompactor(max_tokens=10, preserve_recent=1)
        compactor._previous_summary = "STALE summary from an earlier LLM pass"
        compactor.strategy = CompactionStrategy.TRUNCATE
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1 with a good amount of content here"},
            {"role": "assistant", "content": "a1 with a good amount of content too"},
            {"role": "user", "content": "u2 with even more content to force compaction"},
        ]
        _, result = compactor.compact(messages)
        assert "STALE" not in (result.summary or "")
        assert result.summary == ""


class TestToolPairPreservation:
    """Compaction must never split an assistant tool_calls message from its
    matching tool result (Issue #3559): strict providers 400 on an orphaned
    tool message.
    """

    @staticmethod
    def _has_orphan_tool(messages):
        """Return True if any tool result lacks a preceding tool_calls id or
        any tool_calls id lacks a following tool result."""
        call_ids = set()
        response_ids = set()
        for m in messages:
            for tc in (m.get("tool_calls") or []):
                if isinstance(tc, dict) and tc.get("id"):
                    call_ids.add(tc["id"])
            if m.get("tool_call_id"):
                response_ids.add(m["tool_call_id"])
        return bool(response_ids - call_ids) or bool(call_ids - response_ids)

    @staticmethod
    def _conversation_with_pairs():
        """Long conversation where a tool pair sits right on the boundary."""
        msgs = [{"role": "system", "content": "system prompt"}]
        for i in range(6):
            msgs.append({"role": "user", "content": f"user turn {i} with some content"})
            msgs.append({
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"call_{i}", "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"}}],
            })
            msgs.append({"role": "tool", "tool_call_id": f"call_{i}",
                         "content": f"tool result {i} " + "x" * 80})
            msgs.append({"role": "assistant", "content": f"assistant reply {i}"})
        return msgs

    def test_snap_boundary_moves_off_orphan_tool(self):
        compactor = ContextCompactor(max_tokens=100)
        msgs = [
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_1", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "res"},
            {"role": "user", "content": "next"},
        ]
        # A boundary of 1 would keep the tool result but drop its tool_calls.
        assert compactor._snap_to_pair_boundary(msgs, 1) == 0
        # A boundary that keeps the whole pair is left untouched.
        assert compactor._snap_to_pair_boundary(msgs, 2) == 2

    def test_sliding_window_preserves_pairs(self):
        # preserve_recent=2 lands the boundary between a tool result and its
        # emitting assistant tool_calls in the original (buggy) code.
        compactor = ContextCompactor(max_tokens=200, target_tokens=150,
                                     strategy=CompactionStrategy.SLIDING,
                                     preserve_recent=2)
        compacted, _ = compactor.compact(self._conversation_with_pairs())
        assert not self._has_orphan_tool(compacted)

    def test_summarize_preserves_pairs(self):
        compactor = ContextCompactor(max_tokens=200, target_tokens=150,
                                     strategy=CompactionStrategy.SUMMARIZE,
                                     preserve_recent=2)
        compacted, _ = compactor.compact(self._conversation_with_pairs())
        assert not self._has_orphan_tool(compacted)

    def test_prune_preserves_pairs(self):
        compactor = ContextCompactor(max_tokens=200, target_tokens=150,
                                     strategy=CompactionStrategy.PRUNE,
                                     preserve_recent=2)
        compacted, _ = compactor.compact(self._conversation_with_pairs())
        assert not self._has_orphan_tool(compacted)

    def test_truncate_preserves_pairs(self):
        # TRUNCATE is the default strategy: it must also keep tool pairs intact,
        # both at the recent-window boundary and while dropping older messages
        # one pair at a time to hit the target budget.
        compactor = ContextCompactor(max_tokens=200, target_tokens=150,
                                     strategy=CompactionStrategy.TRUNCATE,
                                     preserve_recent=2)
        compacted, _ = compactor.compact(self._conversation_with_pairs())
        assert not self._has_orphan_tool(compacted)

    def test_truncate_drops_tool_pair_together(self):
        # A tight budget forces the truncate loop to shed older messages. The
        # assistant tool_calls message and its result must be dropped together,
        # never leaving an orphaned tool result at the head of the window.
        compactor = ContextCompactor(max_tokens=50, target_tokens=30,
                                     strategy=CompactionStrategy.TRUNCATE,
                                     preserve_recent=4)
        compacted, _ = compactor.compact(self._conversation_with_pairs())
        assert not self._has_orphan_tool(compacted)



class TestPreserveSystemFalse:
    """preserve_system=False: system messages are ordinary messages.

    Regression: SLIDING dropped system messages unconditionally (even the
    newest message), while SUMMARIZE/PRUNE kept them verbatim outside the
    preserve_recent window. TRUNCATE and preview_older_slice already treat
    them as ordinary turns.
    """

    def _old_system_conversation(self):
        return [
            {"role": "system", "content": "OLD-SYSTEM " + "x" * 400},
            {"role": "user", "content": "first question " + "y" * 200},
            {"role": "assistant", "content": "first answer " + "z" * 200},
            {"role": "user", "content": "latest question"},
        ]

    def _compactor(self, strategy, **kwargs):
        return ContextCompactor(
            max_tokens=50, target_tokens=40, strategy=strategy,
            preserve_system=False, preserve_recent=1, **kwargs,
        )

    @pytest.mark.parametrize("strategy", [
        CompactionStrategy.SLIDING, CompactionStrategy.SMART,
    ])
    def test_sliding_keeps_newest_system_message(self, strategy):
        messages = [
            {"role": "user", "content": "old " + "y" * 400},
            {"role": "assistant", "content": "reply " + "z" * 400},
            {"role": "system", "content": "NEWEST-SYSTEM"},
        ]
        compacted, _ = self._compactor(strategy).compact(messages)
        assert compacted == [{"role": "system", "content": "NEWEST-SYSTEM"}]

    def test_summarize_does_not_keep_old_system_verbatim(self):
        compacted, _ = self._compactor(
            CompactionStrategy.SUMMARIZE
        ).compact(self._old_system_conversation())
        contents = [m["content"] for m in compacted]
        assert not any(c.startswith("OLD-SYSTEM") for c in contents)
        assert contents[-1] == "latest question"

    def test_prune_does_not_hoist_system_message(self):
        messages = [
            {"role": "user", "content": "first " + "y" * 400},
            {"role": "system", "content": "MID-SYSTEM"},
            {"role": "user", "content": "latest question"},
        ]
        compacted, _ = self._compactor(CompactionStrategy.PRUNE).compact(messages)
        assert [m["role"] for m in compacted] == ["user", "system", "user"]

    def test_preserve_system_true_still_keeps_system(self):
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.SUMMARIZE,
            preserve_system=True, preserve_recent=1,
        )
        compacted, _ = compactor.compact(self._old_system_conversation())
        assert compacted[0]["content"].startswith("OLD-SYSTEM")

    def test_llm_second_pass_fallback_keeps_previous_summary(self):
        calls = 0
        async def summarize(_prompt):
            nonlocal calls
            calls += 1
            if calls == 1:
                return "EARLIER-FACT"
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        assert any("EARLIER-FACT" in m["content"] for m in first)
        second, _ = asyncio.run(compactor.compact_async(first + [
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest two"},
        ]))
        assert any("EARLIER-FACT" in m["content"] for m in second)
        assert second[-1]["content"] == "latest two"

    def test_llm_no_older_activity_retains_previous_summary(self):
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=3)
        compactor._previous_summary = "EARLIER-FACT"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": "EARLIER-FACT", "_compacted": True},
            {"role": "user", "content": "a " + "x" * 200},
            {"role": "assistant", "content": "b " + "y" * 200},
            {"role": "user", "content": "latest"},
        ]))
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_llm_no_older_activity_does_not_duplicate_summary(self):
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=3)
        compactor._previous_summary = "EARLIER-FACT"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": "EARLIER-FACT", "_compacted": True},
            {"role": "user", "content": "a " + "x" * 200},
            {"role": "assistant", "content": "b " + "y" * 200},
            {"role": "user", "content": "latest"},
        ]))
        assert sum("EARLIER-FACT" in m["content"] for m in compacted) == 1

    @pytest.mark.parametrize("with_failing_fn", [True, False])
    def test_repeated_fallback_does_not_nest_previous_summary(self, with_failing_fn):
        async def summarize(_prompt):
            raise RuntimeError("llm down")
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1,
            llm_summarize_fn=summarize if with_failing_fn else None)
        compactor._previous_summary = "EARLIER-FACT"
        compactor._previous_summary_global_idx = 1
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": "EARLIER-FACT", "_compacted": True},
            {"role": "user", "content": "old " + "x" * 400},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        assert sum("EARLIER-FACT" in m["content"] for m in first) == 1
        second, _ = asyncio.run(compactor.compact_async(first + [
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest two"},
        ]))
        assert sum("EARLIER-FACT" in m["content"] for m in second) == 1

    def test_llm_prompt_excludes_system_messages(self):
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "SUMMARY"
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        asyncio.run(compactor.compact_async([
            {"role": "system", "content": "SECRET-INSTRUCTIONS " + "x" * 400},
            {"role": "user", "content": "old " + "y" * 400},
            {"role": "assistant", "content": "reply " + "z" * 400},
            {"role": "user", "content": "latest"},
        ]))
        assert prompts and "SECRET-INSTRUCTIONS" not in prompts[0]

    def test_llm_prompt_keeps_generated_summary_without_iterative(self):
        # preserve_system=False + iterative off: the generated summary is
        # system-role, but it is conversation history, not internal
        # instructions — the callback must still see it on the next pass,
        # while a genuine system message stays out of the prompt.
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "EARLIER-FACT" if len(prompts) == 1 else "MERGED"
        compactor = ContextCompactor(
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarize,
            config=CompactionConfig(
                max_tokens=50, target_tokens=40, preserve_system=False,
                preserve_recent=1, enable_iterative_summary=False))
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        asyncio.run(compactor.compact_async(
            [{"role": "system",
              "content": "SECRET-INSTRUCTIONS " + "s" * 400}] + first + [
                {"role": "user", "content": "newer " + "z" * 400},
                {"role": "assistant", "content": "newer reply " + "w" * 400},
                {"role": "user", "content": "latest two"},
            ]))
        assert len(prompts) == 2
        assert "EARLIER-FACT" in prompts[1]
        assert "SECRET-INSTRUCTIONS" not in prompts[1]

    def test_llm_prompt_keeps_prior_summary_for_fresh_compactor(self):
        # A fresh compactor (no cached summary) receiving previously
        # compacted history must keep the embedded summary's facts even
        # when the _compacted marker was stripped in transit. Without
        # provenance it may embed developer instructions, so it is
        # carried verbatim in the result, not sent to the callback.
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "MERGED"
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system",
             "content": "[Previous conversation summary]\nEARLIER-FACT"},
            {"role": "system",
             "content": "SECRET-INSTRUCTIONS " + "s" * 400},
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest"},
        ]))
        assert prompts and "EARLIER-FACT" not in prompts[0]
        assert "SECRET-INSTRUCTIONS" not in prompts[0]
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_llm_prompt_does_not_duplicate_summary_with_iterative(self):
        # Iterative on: the hint already carries the cached summary, so the
        # generated-summary message in the older slice must not add a
        # second copy to the prompt.
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "EARLIER-FACT" if len(prompts) == 1 else "MERGED"
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        asyncio.run(compactor.compact_async(first + [
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest two"},
        ]))
        assert len(prompts) == 2
        assert prompts[1].count("EARLIER-FACT") == 1

    @pytest.mark.parametrize("with_failing_fn", [True, False])
    def test_fallback_carries_prior_summary_in_full(self, with_failing_fn):
        # Same loss via the naive paths: a prior summary longer than the
        # 150-char excerpt cap must be carried whole, not truncated.
        async def summarize(_prompt):
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarize if with_failing_fn else None)
        long_summary = "[Previous conversation summary]\n" + "f" * 300 \
            + " EARLIER-FACT"
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": long_summary, "_compacted": True},
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest"},
        ]))
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_sync_llm_summarize_carries_prior_summary_in_full(self):
        compactor = self._compactor(CompactionStrategy.LLM_SUMMARIZE)
        long_summary = "[Previous conversation summary]\n" + "f" * 300 \
            + " EARLIER-FACT"
        compacted, _ = compactor.compact([
            {"role": "system", "content": long_summary, "_compacted": True},
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest"},
        ])
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_no_older_activity_does_not_leak_cached_summary(self):
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=3)
        compactor._previous_summary = "OTHER-CONVERSATION-FACT"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "a " + "x" * 200},
            {"role": "assistant", "content": "b " + "y" * 200},
            {"role": "user", "content": "c " + "z" * 200},
            {"role": "user", "content": "latest"},
        ]))
        assert not any(
            "OTHER-CONVERSATION-FACT" in m["content"] for m in compacted)

    def test_bridge_timeout_fallback_keeps_previous_summary(self):
        # compact() routes LLM_SUMMARIZE through the async bridge; on
        # timeout it falls back to _summarize with _used_previous_summary
        # already set by the async pass. That flag must not make the
        # fallback skip the embedded summary it never prepends.
        calls = 0
        async def summarize(_prompt):
            nonlocal calls
            calls += 1
            return "EARLIER-FACT"
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        compactor._used_previous_summary = True  # bridge-timeout state
        second = compactor._summarize(first + [
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest two"},
        ])
        assert any("EARLIER-FACT" in m["content"] for m in second)

    @pytest.mark.parametrize("strategy,fn", [
        (CompactionStrategy.SUMMARIZE, None),
        (CompactionStrategy.LLM_SUMMARIZE, None),
    ])
    def test_carried_summary_survives_excerpt_cap(self, strategy, fn):
        # Many older messages before the generated summary: the excerpt
        # cap must not slice the carried summary out.
        compactor = self._compactor(strategy, llm_summarize_fn=fn)
        history = [
            {"role": "user", "content": f"turn{i} " + "x" * 200}
            for i in range(14)
        ] + [
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nEARLIER-FACT"},
            {"role": "user", "content": "latest"},
        ]
        compacted, _ = compactor.compact(history)
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_async_fallback_carried_summary_survives_excerpt_cap(self):
        async def summarize(_prompt):
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        history = [
            {"role": "user", "content": f"turn{i} " + "x" * 200}
            for i in range(14)
        ] + [
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nEARLIER-FACT"},
            {"role": "user", "content": "latest"},
        ]
        compacted, _ = asyncio.run(compactor.compact_async(history))
        assert any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_iterative_cache_not_leaked_to_other_conversation(self):
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "EARLIER-FACT" if len(prompts) == 1 else "OTHER"
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=summarize)
        asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old " + "x" * 400},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest"},
        ]))
        other = [
            {"role": "user", "content": f"other{i} " + "z" * 400}
            for i in range(6)
        ]
        compacted, _ = asyncio.run(compactor.compact_async(other))
        assert "EARLIER-FACT" not in prompts[1]
        assert not any("EARLIER-FACT" in m["content"] for m in compacted)

    def test_naive_fallback_never_excerpts_system_text(self):
        # Internal system text excerpted into a generated summary would
        # reach the summarizer callback on the next pass.
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=failing)
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": "SECRET-INSTRUCTIONS"},
            {"role": "user", "content": "old " + "x" * 400},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]))
        assert not any(
            "SECRET-INSTRUCTIONS" in m["content"] for m in first)
        prompts = []
        async def capturing(prompt):
            prompts.append(prompt)
            return "SUMMARY"
        compactor.llm_summarize_fn = capturing
        asyncio.run(compactor.compact_async(first + [
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "newer reply " + "w" * 400},
            {"role": "user", "content": "latest two"},
        ]))
        assert prompts and "SECRET-INSTRUCTIONS" not in prompts[0]

    def test_empty_llm_summary_falls_back_to_naive(self):
        async def empty(_prompt):
            return "   "
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=empty)
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest"},
        ]))
        assert any("old fact" in m["content"] for m in compacted)

    def test_sync_iterative_does_not_duplicate_previous_summary(self):
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1)
        history = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "old fact " + "x" * 400},
            {"role": "assistant", "content": "old reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ]
        for i in range(3):
            compacted, _ = compactor.compact(history)
            assert sum(
                "old fact" in m["content"] for m in compacted) == 1
            history = compacted + [
                {"role": "user", "content": f"newer{i} " + "z" * 400},
                {"role": "assistant", "content": "reply " + "w" * 400},
                {"role": "user", "content": f"latest {i}"},
            ]

    @pytest.mark.parametrize("with_failing_fn", [True, False])
    def test_fallback_keeps_multipart_text_without_payload(self, with_failing_fn):
        # Multipart older messages: text parts (captions) must reach the
        # naive fallback summary; image payloads must not.
        async def summarize(_prompt):
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarize if with_failing_fn else None)
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": [
                {"type": "text", "text": "MULTIPART-FACT " + "x" * 400},
                {"type": "image_url",
                 "image_url": {"url": "data:image/png;base64,SECRETB64"}},
            ]},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest"},
        ]))
        contents = [m["content"] for m in compacted]
        assert any("MULTIPART-FACT" in c for c in contents)
        assert not any("SECRETB64" in c for c in contents)

    def test_prefixed_summary_restored_without_tag_keeps_facts(self):
        # Synchronous summaries put the anti-injection prefix before the
        # header. Restored from a store that stripped _compacted, such a
        # summary must still be recognised as generated history — not
        # skipped as internal system text on the next pass.
        first, _ = self._compactor(CompactionStrategy.LLM_SUMMARIZE).compact([
            {"role": "user", "content": "PREFIX-FACT " + "x" * 400},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest one"},
        ])
        restored = [
            {k: v for k, v in m.items() if k != "_compacted"} for m in first
        ]
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compacted, _ = asyncio.run(self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=failing).compact_async(restored + [
                {"role": "user", "content": "newer " + "z" * 400},
                {"role": "assistant", "content": "reply " + "w" * 400},
                {"role": "user", "content": "latest two"},
            ]))
        assert sum("PREFIX-FACT" in m["content"] for m in compacted) == 1

    def test_developer_messages_are_internal(self):
        # developer is the provider twin of system: it must not reach
        # the summarizer prompt or a naive summary either.
        prompts = []
        async def summarize(prompt):
            prompts.append(prompt)
            return "SUMMARY"
        history = [
            {"role": "developer", "content": "DEV-SECRET " + "x" * 400},
            {"role": "user", "content": "old " + "y" * 400},
            {"role": "assistant", "content": "reply " + "z" * 400},
            {"role": "user", "content": "latest"},
        ]
        asyncio.run(self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=summarize).compact_async(history))
        assert prompts and "DEV-SECRET" not in prompts[0]
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compacted, _ = asyncio.run(self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=failing).compact_async(history))
        assert not any("DEV-SECRET" in m["content"] for m in compacted)

    def test_nested_carried_summaries_not_duplicated(self):
        inner = "[Previous conversation summary]\nNEST-FACT"
        outer = "[Previous conversation summary]\n" + inner + "\nmore"
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compacted, _ = asyncio.run(self._compactor(
            CompactionStrategy.LLM_SUMMARIZE,
            llm_summarize_fn=failing).compact_async([
                {"role": "system", "content": inner, "_compacted": True},
                {"role": "system", "content": outer, "_compacted": True},
                {"role": "user", "content": "newer " + "z" * 400},
                {"role": "assistant", "content": "reply " + "w" * 400},
                {"role": "user", "content": "latest"},
            ]))
        assert sum(m["content"].count("NEST-FACT") for m in compacted) == 1

    def test_short_cached_summary_does_not_bind_other_conversation(self):
        # A short cache appearing inside another conversation's summary
        # must not make the iterative slice skip that history's facts.
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compactor = self._compactor(
            CompactionStrategy.LLM_SUMMARIZE, llm_summarize_fn=failing)
        compactor._previous_summary = "ok"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system",
             "content": "[Previous conversation summary]\nokay OTHER-FACT-1"},
            {"role": "user", "content": "OTHER-FACT-2 " + "x" * 400},
            {"role": "assistant", "content": "reply " + "y" * 400},
            {"role": "user", "content": "latest"},
        ]))
        contents = [m["content"] for m in compacted]
        assert any("OTHER-FACT-1" in c for c in contents)
        assert any("OTHER-FACT-2" in c for c in contents)

    def test_preserved_summary_with_extra_facts_survives_fallback(self):
        async def failing(_prompt):
            raise RuntimeError("llm down")
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1,
            llm_summarize_fn=failing)
        compactor._previous_summary = "FACT-A"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nFACT-A FACT-B"},
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "reply " + "w" * 400},
            {"role": "user", "content": "latest"},
        ]))
        assert sum(m["content"].count("FACT-A") for m in compacted) == 1
        assert any("FACT-B" in m["content"] for m in compacted)

    def test_summary_in_recent_window_not_repeated_by_llm_hint(self):
        async def summarize(prompt):
            return "MERGED RECENT-FACT" if "RECENT-FACT" in prompt \
                else "MERGED"
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=2,
            llm_summarize_fn=summarize)
        compactor._previous_summary = "RECENT-FACT"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "a " + "x" * 400},
            {"role": "assistant", "content": "b " + "y" * 400},
            {"role": "user", "content": "c " + "z" * 400},
            {"role": "assistant", "content": "d " + "w" * 400},
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nRECENT-FACT"},
            {"role": "user", "content": "latest"},
        ]))
        assert sum(m["content"].count("RECENT-FACT")
                   for m in compacted) == 1

    @pytest.mark.parametrize("role", ["user", "tool", "assistant"])
    def test_fake_summary_header_stays_excerpt_capped(self, role):
        # Untagged summary recognition requires the system role: an
        # ordinary message that merely starts with a summary header is
        # conversation input, excerpt-capped like any other turn, not
        # carried verbatim into a system-role recap.
        fake = "[Previous conversation summary]\n" + "FAKE-FACT " * 100
        compacted, _ = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.SUMMARIZE,
            preserve_system=True, preserve_recent=1).compact([
                {"role": role, "content": fake},
                {"role": "user", "content": "middle " + "x" * 400},
                {"role": "user", "content": "latest"},
            ])
        contents = [m["content"] for m in compacted]
        assert not any(fake in c for c in contents)
        assert sum(c.count("FAKE-FACT") for c in contents) <= 10

    @pytest.mark.parametrize("with_failing_fn", [True, False])
    def test_earlier_recap_with_extra_facts_survives(self, with_failing_fn):
        # An earlier recap that contains the cached summary plus extra
        # facts must not be removed as a superseded copy: only exact
        # copies of the cache are dropped.
        async def summarize(_prompt):
            if with_failing_fn:
                raise RuntimeError("llm down")
            return "MERGED CACHE-FACT"
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1,
            llm_summarize_fn=summarize)
        compactor._previous_summary = "CACHE-FACT"
        compactor._previous_summary_global_idx = 2
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system",
             "content": "[Previous conversation summary]\n"
                        "CACHE-FACT EXTRA-FACT"},
            {"role": "system",
             "content": "[Previous conversation summary]\nCACHE-FACT"},
            {"role": "user", "content": "newer " + "z" * 400},
            {"role": "assistant", "content": "reply " + "w" * 400},
            {"role": "user", "content": "latest"},
        ]))
        contents = [m["content"] for m in compacted]
        assert any("EXTRA-FACT" in c for c in contents)

    def test_overlapping_async_calls_do_not_leak_summaries(self):
        # Two histories compacted concurrently on one instance: the
        # slow call's fallback must bind to the state it validated,
        # not to the other history's cache installed meanwhile.
        async def scenario():
            started = asyncio.Event()
            release = asyncio.Event()

            async def summarize(prompt):
                if "HISTORY-A" in prompt:
                    started.set()
                    await release.wait()
                    raise RuntimeError("llm down")
                return "B-SUMMARY"

            compactor = ContextCompactor(
                max_tokens=50, target_tokens=40,
                strategy=CompactionStrategy.LLM_SUMMARIZE,
                preserve_system=True, preserve_recent=1,
                llm_summarize_fn=summarize)
            task_a = asyncio.create_task(compactor.compact_async([
                {"role": "user", "content": "HISTORY-A " + "x" * 400},
                {"role": "assistant", "content": "reply " + "y" * 400},
                {"role": "user", "content": "latest a"},
            ]))
            await started.wait()
            compactor._previous_summary = "B-CACHE"
            compactor._previous_summary_global_idx = 1
            await compactor.compact_async([
                {"role": "system",
                 "content": "[Previous conversation summary]\nB-CACHE"},
                {"role": "user", "content": "HISTORY-B " + "z" * 400},
                {"role": "assistant", "content": "reply " + "w" * 400},
                {"role": "user", "content": "latest b"},
            ])
            release.set()
            compacted_a, _ = await task_a
            return compacted_a

        compacted = asyncio.run(scenario())
        contents = [m["content"] for m in compacted]
        assert any("HISTORY-A" in c for c in contents)
        assert not any("B-CACHE" in c or "B-SUMMARY" in c
                       for c in contents)




    def test_longer_configured_prefix_recognized(self):
        # A configured prefix extending the default must be stripped
        # whole (longest first), not leave its tail before the header.
        from praisonaiagents.compaction.config import COMPACTION_PREFIX
        prefix = COMPACTION_PREFIX + "\nEXTRA-FRAME"
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            config=CompactionConfig(compaction_prefix=prefix))
        assert compactor._is_generated_summary({
            "role": "system",
            "content": prefix + "\n\n[Previous conversation summary]\nFACT"})

    @pytest.mark.parametrize("with_failing_fn", [True, False])
    def test_substring_recap_does_not_drop_exact_cache(self, with_failing_fn):
        # A second recap containing the cache as a substring suppresses
        # the hint/prepend; if the replacement does not carry the cache,
        # the exact cached copy must survive (substring is not proof
        # of coverage -- it can report the opposite fact).
        prompts = []

        async def summarize(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return "CACHE-FACT"
            if with_failing_fn:
                raise RuntimeError("llm down")
            return "NEW-ONLY"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1,
            llm_summarize_fn=summarize)
        first, _ = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "user", "content": "c " + "z" * 300},
            {"role": "user", "content": "latest"},
        ]))
        history = first + [
            {"role": "system",
             "content": "[Previous conversation summary]\n"
                        "NOT CACHE-FACT, opposite"},
        ] + [{"role": "user", "content": f"n{i} " + "q" * 300}
             for i in range(4)] + [{"role": "user", "content": "tail"}]
        compacted, _ = asyncio.run(compactor.compact_async(history))
        contents = [m["content"] for m in compacted]
        assert any(c.endswith("CACHE-FACT") and "NOT" not in c
                   for c in contents)

    def test_result_summary_is_current_pass_not_retained_recap(self):
        # An old tagged recap retained in the recent suffix sits after
        # the new summary; result.summary must be the new one.
        async def summarize(_prompt):
            return "NEW-SUMMARY"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=1,
            llm_summarize_fn=summarize)
        compacted, result = asyncio.run(compactor.compact_async([
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nOLD-RECAP"},
        ]))
        assert "NEW-SUMMARY" in result.summary
        assert "OLD-RECAP" not in result.summary

    def test_unverified_recap_never_reaches_summarizer(self):
        # A pre-upgrade recap restored without its tag may embed
        # developer instructions. It is carried verbatim in the live
        # history, never forwarded to the callback -- including on
        # the next pass, where the carried copy is tagged.
        prompts = []

        async def summarize(prompt):
            prompts.append(prompt)
            return "MERGED"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=1,
            llm_summarize_fn=summarize)
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system",
             "content": "[Previous conversation summary]\nDEV-SECRET fact"},
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "user", "content": "latest"},
        ]))
        assert "DEV-SECRET" not in prompts[-1]
        assert any("DEV-SECRET" in m["content"] for m in compacted)
        history = compacted + [
            {"role": "user", "content": f"n{i} " + "q" * 300}
            for i in range(4)] + [{"role": "user", "content": "tail"}]
        compacted, _ = asyncio.run(compactor.compact_async(history))
        assert all("DEV-SECRET" not in p for p in prompts)
        assert any("DEV-SECRET" in m["content"] for m in compacted)

    def test_unverified_cache_carried_into_returned_history(self):
        # Iterative slice excludes the cache message and the prompt
        # must not receive it: carry it verbatim, provenance intact.
        prompts = []

        async def summarize(prompt):
            prompts.append(prompt)
            return "NEW-SUMMARY"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=1,
            llm_summarize_fn=summarize)
        compactor._previous_summary = "UNVERIFIED-CACHE-FACT"
        compactor._previous_summary_unverified = True
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "_compacted": True, "_unverified_recap": True,
             "content": "[Previous conversation summary]\nUNVERIFIED-CACHE-FACT"},
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "user", "content": "c " + "z" * 300},
            {"role": "user", "content": "latest"},
        ]))
        assert all("UNVERIFIED-CACHE-FACT" not in p for p in prompts)
        carried = [m for m in compacted
                   if "UNVERIFIED-CACHE-FACT" in m["content"]]
        assert carried and carried[0].get("_unverified_recap")

    def test_strip_internal_tags_makes_recap_provider_ready(self):
        # Provenance tags are compactor-internal: once a recap is
        # adopted into the live request history they must not reach
        # the provider, matching what a resumed session renders.
        recap = {"role": "system", "content": "summary",
                 "_compacted": True, "_verified_recap": True,
                 "_original_count": 3, "_iterative": True,
                 "_focus_topic": "", "_fallback": True,
                 "_llm_generated": True}
        turn = {"role": "user", "content": "hi"}
        messages = [recap, turn]
        ContextCompactor.strip_internal_tags(messages)
        assert recap == {"role": "system", "content": "summary"}
        assert messages[0] is recap and messages[1] is turn

    def test_paraphrased_replacement_drops_exact_cache_copy(self):
        # Trusted cache reached the prompt via the hint, so a
        # paraphrasing callback still replaces the exact copy.
        async def summarize(_prompt):
            return "PARAPHRASED-FACTS"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=True, preserve_recent=1,
            llm_summarize_fn=summarize)
        compactor._previous_summary = "CACHE-FACT"
        compactor._previous_summary_global_idx = 1
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "content": "CACHE-FACT", "_compacted": True},
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "user", "content": "c " + "z" * 300},
            {"role": "user", "content": "latest"},
        ]))
        assert not any(m["content"] == "CACHE-FACT" for m in compacted)
        assert any("PARAPHRASED-FACTS" in m["content"] for m in compacted)

    def test_legacy_tagged_recap_never_reaches_summarizer(self):
        # The pre-upgrade writer tagged recaps that excerpted
        # developer text; the tag alone is not provenance.
        prompts = []

        async def summarize(prompt):
            prompts.append(prompt)
            return "MERGED"

        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.LLM_SUMMARIZE,
            preserve_system=False, preserve_recent=1,
            llm_summarize_fn=summarize)
        compacted, _ = asyncio.run(compactor.compact_async([
            {"role": "system", "_compacted": True,
             "content": "[Compacted conversation history - summarize "
                        "key points]\nDEV-SECRET excerpt"},
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "user", "content": "latest"},
        ]))
        assert all("DEV-SECRET" not in p for p in prompts)
        assert any("DEV-SECRET" in m["content"] for m in compacted)

    def test_sliding_pass_reports_no_summary(self):
        # A retained old recap is not this pass's summary.
        compactor = ContextCompactor(
            max_tokens=50, target_tokens=40,
            strategy=CompactionStrategy.SLIDING,
            preserve_system=False, preserve_recent=2)
        _, result = compactor.compact([
            {"role": "user", "content": "a " + "x" * 300},
            {"role": "assistant", "content": "b " + "y" * 300},
            {"role": "system", "_compacted": True,
             "content": "[Previous conversation summary]\nOLD-RECAP"},
            {"role": "user", "content": "latest"},
        ])
        assert result.summary == ""

    def test_substring_in_replacement_does_not_retire_exact_cache(self):
        # A competing recap quoting the cache (even to contradict it)
        # carried into a replacement is not proof the replacement
        # covers the cached facts; only tracked carry/prompt coverage
        # may retire the exact copy.
        compactor = self._compactor(CompactionStrategy.LLM_SUMMARIZE)
        cache = "[Previous conversation summary]\nCACHE-FACT"
        exact = {"role": "system", "_compacted": True, "content": cache}
        quoting = f"NOT true: {cache} is wrong"
        kept = compactor._drop_superseded_summaries(
            [exact], cache, replacement=quoting)
        assert kept == [exact]
        dropped = compactor._drop_superseded_summaries(
            [exact], cache, replacement="paraphrase",
            replacement_covers=True)
        assert dropped == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
