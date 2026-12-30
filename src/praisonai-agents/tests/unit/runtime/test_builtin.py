"""Tests for built-in PraisonAI runtime."""

import pytest
from unittest.mock import patch
from praisonaiagents.runtime.builtin import PraisonAIRuntime
from praisonaiagents.runtime.protocols import RuntimeResult, RuntimeDelta


def test_praisonai_runtime_initialization():
    """Test PraisonAI runtime initialization."""
    runtime = PraisonAIRuntime()
    
    assert runtime.runtime_id == "praisonai"
    assert hasattr(runtime, 'supports')
    assert hasattr(runtime, 'run_turn')
    assert hasattr(runtime, 'stream_turn')


def test_praisonai_runtime_supports():
    """Test PraisonAI runtime supports method."""
    runtime = PraisonAIRuntime()
    
    # Should support all models
    assert runtime.supports() is True
    assert runtime.supports("gpt-4") is True
    assert runtime.supports("claude-3") is True
    assert runtime.supports("unknown-model") is True


@pytest.mark.asyncio
async def test_praisonai_runtime_run_turn():
    """Test PraisonAI runtime run_turn method."""
    runtime = PraisonAIRuntime()
    
    async def _answer(self, prompt, **kwargs):  # no real, billed call
        return "Hello"

    with patch("praisonaiagents.agent.agent.Agent.achat", _answer):
        result = await runtime.run_turn("Hello test")
    
    # Always verify result structure, even if there's an error
    assert isinstance(result, RuntimeResult)
    assert isinstance(result.content, str)
    assert isinstance(result.metadata, dict)
    assert result.metadata.get('runtime') == 'praisonai'
    
    # Either we have content or an error, but not neither
    if not result.content:
        assert result.error is not None


@pytest.mark.asyncio
async def test_praisonai_runtime_run_turn_with_params():
    """Test PraisonAI runtime with various parameters."""
    runtime = PraisonAIRuntime()

    # achat is stubbed: without this the test made a real billed call to the
    # provider, and its result depended on whoever ran it having model access.
    # The empty return stands in for any failed call.
    async def _empty_achat(self, prompt, **kwargs):
        return ""

    with patch("praisonaiagents.agent.agent.Agent.achat", _empty_achat):
        result = await runtime.run_turn(
            "Hello test",
            system_prompt="You are a helpful assistant",
            model_ref="gpt-3.5-turbo",
            temperature=0.7,
            max_tokens=100
        )
    
    assert isinstance(result, RuntimeResult)
    assert isinstance(result.content, str)
    assert isinstance(result.metadata, dict)
    assert result.metadata.get('runtime') == 'praisonai'
    
    # Runtime should handle missing API keys gracefully
    if not result.content:
        assert result.error is not None


@pytest.mark.asyncio
async def test_praisonai_runtime_stream_turn():
    """Test PraisonAI runtime stream_turn method."""
    runtime = PraisonAIRuntime()

    # Stubbed for the same reason as the sibling test above: unstubbed this
    # made a real billed provider call, and the assertions only concern the
    # shape of the deltas, not what a model said.
    async def _empty_achat(self, prompt, **kwargs):
        return ""

    deltas = []
    with patch("praisonaiagents.agent.agent.Agent.achat", _empty_achat):
        async for delta in runtime.stream_turn(
            "Hello test",
            system_prompt="You are a helpful assistant"
        ):
            assert isinstance(delta, RuntimeDelta)
            assert hasattr(delta, 'type')
            assert hasattr(delta, 'content')
            assert hasattr(delta, 'metadata')
            assert delta.metadata.get('runtime') == 'praisonai'
            deltas.append(delta)
        
            # Limit collection for tests
            if len(deltas) >= 5:
                break
    
    # Should have received at least one delta (even if error)
    assert len(deltas) > 0
    
    # Check if we got an error delta
    error_deltas = [d for d in deltas if d.type == 'error']
    if error_deltas:
        # If error, it should have content explaining the error
        assert any(d.content for d in error_deltas)


@pytest.mark.asyncio 
async def test_praisonai_runtime_error_handling():
    """Test PraisonAI runtime error handling."""
    runtime = PraisonAIRuntime()
    
    async def _refused(self, prompt, **kwargs):  # no real call
        raise ValueError("model not found")

    with patch("praisonaiagents.agent.agent.Agent.achat", _refused):
        result = await runtime.run_turn("Hello test", model_ref="definitely-not-a-real-model-12345")

    # Should return a RuntimeResult with error, not raise exception
    assert isinstance(result, RuntimeResult)
    assert result.content == ""
    assert result.error == "model not found"


def test_praisonai_runtime_metadata():
    """Test that runtime includes proper metadata."""
    runtime = PraisonAIRuntime()
    
    # Check runtime identification
    assert runtime.runtime_id == "praisonai"