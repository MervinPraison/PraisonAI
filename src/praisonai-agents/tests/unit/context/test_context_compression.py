"""ContextCompressor and LLMContextCompressorOptimizer without an LLM (#1806).

These were script-style checks that caught every exception and returned
True/False, so pytest passed them whatever happened; two had been failing
silently (``compress()`` is async, and the estimator method is
``estimate_messages``). They now assert.
"""

import asyncio

import pytest

from praisonaiagents.context.compressor import ContextCompressor
from praisonaiagents.context.optimizer import LLMContextCompressorOptimizer
from praisonaiagents.context.tokens import estimate_messages_tokens, get_estimator


def test_context_compressor():
    """Test the new ContextCompressor class."""
    # Create test messages
    messages = []
    
    # Add system message
    messages.append({
        "role": "system",
        "content": "You are a helpful assistant specialized in Python programming."
    })
    
    # Add conversation history
    for i in range(10):
        messages.append({
            "role": "user", 
            "content": f"Question {i+1}: Can you help me understand Python concept number {i+1}?"
        })
        messages.append({
            "role": "assistant",
            "content": f"Answer {i+1}: Certainly! Python concept {i+1} is important because it helps with programming efficiency and code readability. Here's a detailed explanation that goes on for quite a while to make this message longer and more realistic for testing compression scenarios."
        })
    
    original_tokens = estimate_messages_tokens(messages)
    
    # Test ContextCompressor with fallback (no LLM)
    compressor = ContextCompressor(llm=None, enable_session_tracking=True)
    
    result = asyncio.run(compressor.compress(
        messages=messages,
        summary_target_tokens=150,
        protect_last_n_tokens=500
    ))

    assert len(result.messages) < len(messages)
    assert result.final_tokens < original_tokens
    assert result.tokens_saved > 0


def _tool_exchange_conversation():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Find the config file."},
        {"role": "assistant", "content": "Sure, let me look."},
    ]
    for i in range(5):
        messages.append({"role": "user", "content": f"Question {i}: " + "details " * 60})
        messages.append({"role": "assistant", "content": f"Answer {i}: " + "explanation " * 60})
    messages.append({
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "search_files", "arguments": '{"pattern": "' + "x" * 2000 + '"}'},
        }],
    })
    messages.append({"role": "tool", "tool_call_id": "call_1", "content": "config.yaml"})
    messages.append({"role": "assistant", "content": "Found config.yaml."})
    return messages


def _assert_tool_results_follow_their_call(messages):
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool":
            prev = messages[idx - 1]
            assert prev.get("role") == "tool" or prev.get("tool_calls"), messages


def test_compressor_tail_does_not_start_on_orphaned_tool_result():
    """The protected tail must not keep a tool result whose call is compressed."""
    compressor = ContextCompressor(llm=None, enable_session_tracking=False)
    messages = _tool_exchange_conversation()
    # Budget fits the tool result and the final reply, not the large call.
    result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=60))
    assert result.middle_compressed_count > 0
    _assert_tool_results_follow_their_call(result.messages)


def test_compressor_keeps_results_of_a_call_in_the_protected_head():
    """Results of a call kept by the protected head must stay in the output."""
    compressor = ContextCompressor(llm=None, enable_session_tracking=False)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Find the config file."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "search_files", "arguments": "{}"},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "config.yaml"},
        {"role": "assistant", "content": "Found config.yaml."},
    ]
    result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=20_000))
    assert result.messages == messages
    _assert_tool_results_follow_their_call(result.messages)


def test_compressor_keeps_first_tool_exchange_ahead_of_summary():
    compressor = ContextCompressor(llm=None, enable_session_tracking=False)
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Find the configuration."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "first", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            {"id": "second", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "first", "content": "first result"},
        {"role": "tool", "tool_call_id": "second", "content": "configuration.yaml"},
        {"role": "assistant", "content": "Older explanation " * 60},
        {"role": "user", "content": "What was the filename?"},
    ]

    result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=150))

    assert result.middle_compressed_count == 1
    assert result.messages[:5] == messages[:5]
    assert result.messages[-1] == messages[-1]


@pytest.mark.parametrize("synchronous", [False, True], ids=["async", "sync"])
def test_noncontiguous_protected_head_summarizes_skipped_messages(synchronous, monkeypatch):
    messages = [
        {"role": "system", "content": "Initial policy"},
        {"role": "user", "content": "Find the configuration."},
        {"role": "system", "content": "Additional detail"},
        {"role": "system", "content": "Another detail"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "config", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "config", "content": "config.yaml"},
        {"role": "assistant", "content": "Older explanation " * 60},
        {"role": "user", "content": "What was the filename?"},
    ]
    summarized = []

    def summarize(middle):
        summarized.extend(middle)
        return "A short summary"

    if synchronous:
        optimizer = LLMContextCompressorOptimizer(protect_last_n_tokens=150)
        monkeypatch.setattr(optimizer, "_create_enhanced_summary", summarize)
        result = optimizer._sync_compress(messages, target_tokens=200)
    else:
        compressor = ContextCompressor(llm=None, enable_session_tracking=False)
        monkeypatch.setattr(compressor, "_create_fallback_summary", summarize)
        result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=150))

    assert summarized == [messages[2], messages[3], messages[6]]
    assert result.messages[:4] == [messages[0], messages[1], messages[4], messages[5]]
    assert result.messages[-1] == messages[-1]


def test_compressor_keeps_reused_message_objects_at_distinct_positions(monkeypatch):
    compressor = ContextCompressor(llm=None, enable_session_tracking=False)
    repeated = {"role": "assistant", "content": "The configuration is ready."}
    first_request = {"role": "user", "content": "Find the configuration."}
    older = {"role": "assistant", "content": "Detailed explanation " * 60}
    latest = {"role": "user", "content": "Can you repeat the filename?"}
    messages = [first_request, repeated, repeated, older, repeated, latest]
    summarized = []

    def summarize(middle):
        summarized.extend(middle)
        return "A short summary"

    monkeypatch.setattr(compressor, "_create_fallback_summary", summarize)
    result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=45))

    assert summarized == [repeated, older]
    assert result.messages[:2] == [first_request, repeated]
    assert result.messages[-2:] == [repeated, latest]


@pytest.mark.parametrize("synchronous", [False, True], ids=["async", "sync"])
def test_oversize_first_tool_exchange_is_summarized_together(synchronous, monkeypatch):
    messages = [
        {"role": "user", "content": "Find the configuration."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "config", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        ]},
        {"role": "tool", "tool_call_id": "config", "content": "Oversized tool response " * 80},
        {"role": "user", "content": "What was the filename?"},
    ]
    summarized = []

    def summarize(middle):
        summarized.extend(middle)
        return "The filename is config.yaml."

    if synchronous:
        optimizer = LLMContextCompressorOptimizer(protect_last_n_tokens=150)
        monkeypatch.setattr(optimizer, "_create_enhanced_summary", summarize)
        result = optimizer._sync_compress(messages, target_tokens=150)
    else:
        compressor = ContextCompressor(llm=None, enable_session_tracking=False)
        monkeypatch.setattr(compressor, "_create_fallback_summary", summarize)
        result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=150))

    assert summarized == messages[1:3]
    assert result.messages[0] == messages[0]
    assert result.messages[-1] == messages[-1]
    assert all(message.get("role") != "tool" and not message.get("tool_calls") for message in result.messages)


@pytest.mark.parametrize("use_optimizer", [False, True], ids=["compressor", "optimizer"])
def test_preserves_completed_first_turn_when_there_is_no_middle_context(use_optimizer):
    messages = [
        {"role": "system", "content": "Help with configuration."},
        {"role": "user", "content": "What code did the tool report?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "id": "lookup", "type": "function", "function": {
                "name": "lookup", "arguments": '{"query": "' + "nested query " * 100 + '"}',
            },
        }]},
        {"role": "tool", "tool_call_id": "lookup", "name": "lookup",
         "content": "Arbitrary tool value: bluestone 307"},
    ]
    budget = 80
    assert estimate_messages_tokens(messages[-1:]) < budget < estimate_messages_tokens(messages[-2:])

    if use_optimizer:
        optimizer = LLMContextCompressorOptimizer(llm_client=None, protect_last_n_tokens=budget)
        result_messages, _ = optimizer.optimize(messages, target_tokens=budget)
    else:
        compressor = ContextCompressor(llm=None, enable_session_tracking=False)
        result = asyncio.run(compressor.compress(messages, protect_last_n_tokens=budget))
        result_messages = result.messages

    assert result_messages == messages


def test_optimizer_keeps_current_user_when_larger_than_optimization_target():
    latest = {"role": "user", "content": "Current instructions and context. " * 40}
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Find the configuration."},
        {"role": "assistant", "content": "Sure."},
        {"role": "assistant", "content": "An old explanation. " * 200},
        latest,
    ]
    optimizer = LLMContextCompressorOptimizer(llm_client=None, protect_last_n_tokens=750)
    target_tokens = 150
    assert target_tokens < estimate_messages_tokens([latest]) < optimizer.protect_last_n_tokens

    result_messages, _ = optimizer.optimize(messages, target_tokens=target_tokens)

    assert result_messages[-1] == latest


def test_llm_context_compressor_optimizer():
    """Test the LLMContextCompressorOptimizer class."""
    
    # Create test messages
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hello! How can I help you today?"},
        {"role": "user", "content": "Tell me about Python"},
        {"role": "assistant", "content": "Python is a versatile programming language."},
        {"role": "user", "content": "What about lists?"},
        {"role": "assistant", "content": "Lists in Python are ordered collections."},
        {"role": "user", "content": "Thanks for the help"},
        {"role": "assistant", "content": "You're welcome! Happy to help anytime."}
    ]
    
    original_tokens = estimate_messages_tokens(messages)

    # Under the target: returned untouched, no summary.
    result_messages, result = LLMContextCompressorOptimizer(llm_client=None).optimize(
        messages, target_tokens=original_tokens + 1
    )
    assert result_messages == messages
    assert result.tokens_saved == 0 and not result.summary_added

    # Over the target with a small protected tail: the middle is summarised.
    optimizer = LLMContextCompressorOptimizer(
        llm_client=None, protect_last_n_tokens=10, summary_target_tokens=50
    )
    result_messages, result = optimizer.optimize(messages, target_tokens=original_tokens // 2)

    assert len(result_messages) < len(messages)
    assert result.tokens_saved > 0
    assert result.optimized_tokens < original_tokens
    assert result.summary_added
    assert result_messages[0] == messages[0]


def test_tokenization_improvements():
    """Test the improved tokenization features."""
    
    test_message = {
        "role": "assistant",
        "content": "This is a test message for tokenization with various words and punctuation!"
    }

    for use_accurate in (False, True):
        tokens = get_estimator(use_accurate=use_accurate).estimate_messages([test_message])
        assert isinstance(tokens, int) and tokens > 0, use_accurate

