"""Tests for token estimation module."""

import pytest


class TestTokenEstimation:
    """Tests for token estimation functions."""
    
    def test_estimate_tokens_heuristic_empty(self):
        """Test empty string returns 0."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        assert estimate_tokens_heuristic("") == 0
    
    def test_estimate_tokens_heuristic_ascii(self):
        """Test ASCII text estimation."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        # ~4 chars per token for ASCII
        text = "Hello world"  # 11 chars
        tokens = estimate_tokens_heuristic(text)
        assert 2 <= tokens <= 4  # Should be ~2-3 tokens
    
    def test_estimate_tokens_heuristic_long_text(self):
        """Test longer text estimation."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        text = "a" * 400  # 400 ASCII chars
        tokens = estimate_tokens_heuristic(text)
        assert 90 <= tokens <= 110  # Should be ~100 tokens
    
    def test_estimate_tokens_heuristic_non_ascii(self):
        """Test non-ASCII text has higher token count."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        ascii_text = "hello"
        non_ascii_text = "你好世界"  # Chinese
        
        ascii_tokens = estimate_tokens_heuristic(ascii_text)
        non_ascii_tokens = estimate_tokens_heuristic(non_ascii_text)
        
        # Non-ASCII should have higher token density
        assert non_ascii_tokens > ascii_tokens
    
    def test_estimate_message_tokens_simple(self):
        """Test simple message token estimation."""
        from praisonaiagents.context.tokens import estimate_message_tokens
        
        msg = {"role": "user", "content": "Hello world"}
        tokens = estimate_message_tokens(msg)
        
        # Should include role overhead + content
        assert tokens > 0
        assert tokens < 20
    
    def test_estimate_message_tokens_empty_content(self):
        """Test message with empty content."""
        from praisonaiagents.context.tokens import estimate_message_tokens
        
        msg = {"role": "user", "content": ""}
        tokens = estimate_message_tokens(msg)
        
        # Should have role overhead
        assert tokens >= 4
    
    def test_estimate_message_tokens_multipart(self):
        """Test multipart content message."""
        from praisonaiagents.context.tokens import estimate_message_tokens
        
        msg = {
            "role": "user",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": "World"},
            ]
        }
        tokens = estimate_message_tokens(msg)
        assert tokens > 0
    
    def test_estimate_message_tokens_tool_call(self):
        """Test message with tool calls."""
        from praisonaiagents.context.tokens import estimate_message_tokens
        
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_123",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}'
                    }
                }
            ]
        }
        tokens = estimate_message_tokens(msg)
        assert tokens > 10  # Should include tool call overhead
    
    def test_estimate_messages_tokens_list(self):
        """Test estimating tokens for message list."""
        from praisonaiagents.context.tokens import estimate_messages_tokens
        
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        tokens = estimate_messages_tokens(messages)
        assert tokens > 0
        assert tokens < 100
    
    def test_estimate_messages_tokens_empty(self):
        """Test empty message list."""
        from praisonaiagents.context.tokens import estimate_messages_tokens
        assert estimate_messages_tokens([]) == 0
    
    def test_estimate_tool_schema_tokens(self):
        """Test tool schema token estimation."""
        from praisonaiagents.context.tokens import estimate_tool_schema_tokens
        
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        }
                    }
                }
            }
        ]
        tokens = estimate_tool_schema_tokens(tools)
        assert tokens > 0
    
    def test_estimate_tool_schema_tokens_empty(self):
        """Test empty tool list."""
        from praisonaiagents.context.tokens import estimate_tool_schema_tokens
        assert estimate_tool_schema_tokens([]) == 0
    
    def test_token_estimator_impl(self):
        """Test TokenEstimatorImpl class."""
        from praisonaiagents.context.tokens import TokenEstimatorImpl
        
        estimator = TokenEstimatorImpl(use_accurate=False)
        
        assert estimator.estimate("Hello") > 0
        assert estimator.estimate_messages([{"role": "user", "content": "Hi"}]) > 0
        assert estimator.estimate_tools([]) == 0
    
    def test_estimate_message_tokens_tool_calls_none(self):
        """tool_calls=None (OpenAI SDK model_dump()) must not raise."""
        from praisonaiagents.context.tokens import (
            estimate_message_tokens,
            estimate_messages_tokens,
        )
        msg = {"role": "assistant", "content": "Hello there", "tool_calls": None}
        plain = {"role": "assistant", "content": "Hello there"}
        assert estimate_message_tokens(msg) == estimate_message_tokens(plain)
        assert estimate_messages_tokens([msg]) > 0

    def test_estimate_message_tokens_dict_arguments(self):
        """Tool call arguments given as a dict are counted like their JSON."""
        from praisonaiagents.context.tokens import estimate_message_tokens
        as_dict = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "search", "arguments": {"query": "weather in Paris"}}}
            ],
        }
        as_str = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"function": {"name": "search", "arguments": '{"query": "weather in Paris"}'}}
            ],
        }
        assert estimate_message_tokens(as_dict) == estimate_message_tokens(as_str)

        empty_dict = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "ping", "arguments": {}}}],
        }
        empty_str = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"function": {"name": "ping", "arguments": "{}"}}],
        }
        assert estimate_message_tokens(empty_dict) == estimate_message_tokens(empty_str)

    def test_get_estimator(self):
        """Test get_estimator factory."""
        from praisonaiagents.context.tokens import get_estimator
        
        estimator = get_estimator(use_accurate=False)
        assert estimator is not None
        assert estimator.estimate("test") > 0


    def test_get_estimator_respects_model(self, monkeypatch):
        """A different model must not reuse the cached estimator of another model."""
        from praisonaiagents.context import tokens
        from praisonaiagents.context.tokens import get_estimator

        # Restore the module-level cache on teardown.
        monkeypatch.setattr(tokens, "_default_estimator", None)
        assert get_estimator(use_accurate=True, model="gpt-4").model == "gpt-4"
        assert get_estimator(use_accurate=True, model="gpt-4o").model == "gpt-4o"
        assert get_estimator(use_accurate=True, model="gpt-4o") is get_estimator(
            use_accurate=True, model="gpt-4o"
        )

    def test_get_estimator_returns_checked_model_during_concurrent_lookup(self, monkeypatch):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        from praisonaiagents.context import tokens

        checking = Event()
        cache_replaced = Event()

        class CachedEstimator:
            use_accurate = False

            @property
            def model(self):
                if not checking.is_set():
                    checking.set()
                    assert cache_replaced.wait(5)
                return "gpt-4"

        cached = CachedEstimator()
        monkeypatch.setattr(tokens, "_default_estimator", cached)
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(tokens.get_estimator, model="gpt-4")
            try:
                assert checking.wait(5)
                assert tokens.get_estimator(model="gpt-4o").model == "gpt-4o"
            finally:
                cache_replaced.set()
            assert first.result(timeout=5) is cached


class TestTokenEstimationAccuracy:
    """Tests for estimation accuracy."""
    
    def test_consistency(self):
        """Test that estimation is consistent."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        
        text = "The quick brown fox jumps over the lazy dog"
        
        # Should return same value each time
        result1 = estimate_tokens_heuristic(text)
        result2 = estimate_tokens_heuristic(text)
        assert result1 == result2
    
    def test_proportional_scaling(self):
        """Test that longer text has more tokens."""
        from praisonaiagents.context.tokens import estimate_tokens_heuristic
        
        short = "Hello"
        long = "Hello " * 100
        
        short_tokens = estimate_tokens_heuristic(short)
        long_tokens = estimate_tokens_heuristic(long)
        
        assert long_tokens > short_tokens * 50


class TestFormatPercent:
    """Tests for format_percent utility function."""
    
    def test_format_percent_zero(self):
        """Test zero value."""
        from praisonaiagents.context import format_percent
        assert format_percent(0) == "0.00%"
    
    def test_format_percent_tiny(self):
        """Test tiny values show <0.1%."""
        from praisonaiagents.context import format_percent
        # 0.0002 = 0.02% which is < 0.1%
        assert format_percent(0.0002) == "<0.1%"
        assert format_percent(0.0005) == "<0.1%"
        assert format_percent(0.0009) == "<0.1%"
    
    def test_format_percent_small(self):
        """Test small values show 2 decimals."""
        from praisonaiagents.context import format_percent
        # 0.002 = 0.2% which is < 1%
        assert format_percent(0.002) == "0.20%"
        assert format_percent(0.005) == "0.50%"
        assert format_percent(0.009) == "0.90%"
    
    def test_format_percent_normal(self):
        """Test normal values show 1 decimal."""
        from praisonaiagents.context import format_percent
        # 0.05 = 5%
        assert format_percent(0.05) == "5.0%"
        assert format_percent(0.5) == "50.0%"
        assert format_percent(0.8) == "80.0%"
        assert format_percent(1.0) == "100.0%"
    
    def test_format_percent_overflow(self):
        """Test overflow values."""
        from praisonaiagents.context import format_percent
        assert format_percent(1.1) == "110.0%"
        assert format_percent(1.5) == "150.0%"


class TestPositiveDimsBoolGuard:
    """Ensure bool values are rejected as image dimensions."""

    def test_positive_dims_rejects_booleans(self):
        from praisonaiagents.context.tokens import _positive_dims

        assert _positive_dims({"width": True, "height": 100}) is None
        assert _positive_dims({"width": 100, "height": True}) is None
        assert _positive_dims({"width": True, "height": True}) is None
        assert _positive_dims({"width": False, "height": 100}) is None
        assert _positive_dims({"width": 640, "height": 480}) == (640, 480)


def test_sdk_tool_calls_count_like_serialized_calls():
    from types import SimpleNamespace

    from praisonaiagents.context.tokens import estimate_messages_tokens

    def estimate(calls):
        return estimate_messages_tokens([
            {"role": "assistant", "content": None, "tool_calls": calls}
        ])

    args = '{"query":"' + "observations " * 100 + '"}'
    function = {"name": "search", "arguments": args}
    call = SimpleNamespace(function=SimpleNamespace(**function))
    serialized = {"function": function}
    expected = estimate([serialized, serialized])
    assert expected > estimate([serialized])
    assert estimate([call, serialized]) == expected
    assert estimate([call, call]) == expected


def test_tool_schema_fallback_keeps_valid_siblings():
    from praisonaiagents.context.tokens import estimate_tool_schema_tokens

    valid = {"type": "function", "function": {"name": "search", "description": "x" * 800}}
    circular = {}
    circular["self"] = circular
    for bad in ({"default": object()}, circular):
        assert estimate_tool_schema_tokens([bad]) == 100
        assert estimate_tool_schema_tokens([bad, valid]) > 300
