"""Unit tests for CLI Backend Protocol."""

import asyncio
import copy
import threading

import pytest
from unittest.mock import AsyncMock, Mock

from praisonaiagents.cli_backend.protocols import (
    CliBackendConfig,
    CliSessionBinding,
    CliBackendResult,
    CliBackendDelta,
    CliBackendProtocol
)


def test_cli_backend_config_defaults():
    """Test CliBackendConfig with default values."""
    config = CliBackendConfig(command="test-cli")
    
    assert config.command == "test-cli"
    assert config.args == []
    assert config.output == "text"
    assert config.input == "arg"
    assert config.session_mode == "none"
    assert config.timeout_ms == 300_000


def test_cli_backend_config_custom():
    """Test CliBackendConfig with custom values."""
    config = CliBackendConfig(
        command="claude",
        args=["-p", "--verbose"],
        output="jsonl",
        session_mode="always",
        clear_env=["API_KEY"],
        timeout_ms=60_000
    )
    
    assert config.command == "claude"
    assert config.args == ["-p", "--verbose"]
    assert config.output == "jsonl"
    assert config.session_mode == "always"
    assert config.clear_env == ["API_KEY"]
    assert config.timeout_ms == 60_000


def test_cli_session_binding():
    """Test CliSessionBinding data structure."""
    binding = CliSessionBinding(
        session_id="test-session",
        auth_profile_id="profile1",
        system_prompt_hash="hash123"
    )
    
    assert binding.session_id == "test-session"
    assert binding.auth_profile_id == "profile1"
    assert binding.system_prompt_hash == "hash123"
    assert binding.mcp_config_hash is None


def test_cli_backend_result():
    """Test CliBackendResult data structure."""
    result = CliBackendResult(
        content="Hello response",
        metadata={"duration": 1.5},
        session_id="session-123"
    )
    
    assert result.content == "Hello response"
    assert result.metadata == {"duration": 1.5}
    assert result.session_id == "session-123"
    assert result.error is None


def test_cli_backend_delta():
    """Test CliBackendDelta data structure."""
    delta = CliBackendDelta(
        type="text",
        content="Hello",
        metadata={"chunk": 1}
    )
    
    assert delta.type == "text"
    assert delta.content == "Hello"
    assert delta.metadata == {"chunk": 1}


def test_cli_backend_protocol_interface():
    """Test that CliBackendProtocol is properly defined."""
    # A real implementation, not a Mock. isinstance() against a
    # runtime_checkable Protocol does not accept a Mock even when every
    # attribute is present -- the check inspects how members are defined, and
    # a Mock's auto-created attributes do not qualify. The protocol also grew a
    # `capabilities` member, which a Mock silently "had" without implementing.
    # A concrete class proves what this test claims: the protocol is
    # implementable and an implementation satisfies it.
    class _Backend:
        def __init__(self):
            self.config = CliBackendConfig(command="test")

        def capabilities(self):
            return None

        async def execute(self, *args, **kwargs):
            return CliBackendResult(content="test")

        async def stream(self, *args, **kwargs):
            yield CliBackendResult(content="test")

    backend = _Backend()

    assert isinstance(backend, CliBackendProtocol)
    for member in ("config", "capabilities", "execute", "stream"):
        assert hasattr(backend, member), f"missing protocol member: {member}"


@pytest.mark.asyncio
async def test_protocol_execution_interface():
    """Test protocol execution interface."""
    mock_backend = Mock()
    mock_backend.config = CliBackendConfig(command="test")
    
    # Mock execute method
    expected_result = CliBackendResult(content="test response")
    mock_backend.execute = AsyncMock(return_value=expected_result)
    
    # Test execution
    result = await mock_backend.execute("test prompt")
    
    assert result == expected_result
    mock_backend.execute.assert_called_once_with("test prompt")


@pytest.mark.asyncio 
async def test_protocol_streaming_interface():
    """Test protocol streaming interface."""
    mock_backend = Mock()
    mock_backend.config = CliBackendConfig(command="test")
    
    # Mock stream method
    async def mock_stream_generator(*args, **kwargs):
        yield CliBackendDelta(type="text", content="Hello")
        yield CliBackendDelta(type="text", content=" World")
    
    mock_backend.stream = mock_stream_generator
    
    # Test streaming
    chunks = []
    async for delta in mock_backend.stream("test prompt"):
        chunks.append(delta)
    
    assert len(chunks) == 2
    assert chunks[0].content == "Hello"
    assert chunks[1].content == " World"


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """An ``Agent`` reads settings from the home folder and the current one."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class _SlowBackend:
    def __init__(self):
        self.resumed = []
        self.running = 0

    async def execute(self, prompt, *, session=None, **kwargs):
        assert self.running == 0, "two turns of one session at the same time"
        self.running += 1
        await asyncio.sleep(0.1)
        self.running -= 1
        self.resumed.append(session.is_resume)
        return CliBackendResult(content="ok")

    async def stream(self, prompt, **kwargs):
        yield CliBackendDelta(type="text", content="ok")


def _agent_with(backend):
    from praisonaiagents import Agent
    agent = Agent(name="coder", instructions="x")
    agent._cli_backend = backend
    return agent


def test_turns_of_one_session_on_different_event_loops_take_turns(isolated):
    """Each thread has its own loop, as parallel workflow branches have."""
    backend = _SlowBackend()
    agent = _agent_with(backend)
    asyncio.run(agent._chat_via_cli_backend("first"))

    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(asyncio.run(agent._chat_via_cli_backend("next"))),
            daemon=True,
        )
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=20)

    assert results == ["ok"] * 4
    assert backend.resumed == [False, True, True, True, True]


def test_a_turn_dropped_with_its_loop_does_not_block_the_next(isolated):
    backend = _SlowBackend()
    agent = _agent_with(backend)

    turn = agent._chat_via_cli_backend("dropped")
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.call_later(0.02, loop.stop)
        task = loop.create_task(turn)
        loop.run_forever()
        turn.close()
        task._log_destroy_pending = False
    finally:
        asyncio.set_event_loop(None)
        loop.close()
    backend.running = 0

    async def after():
        return await asyncio.wait_for(agent._chat_via_cli_backend("next"), 10)

    assert asyncio.run(after()) == "ok"


def test_an_agent_can_be_copied_after_a_turn(isolated):
    agent = _agent_with(_SlowBackend())
    asyncio.run(agent._chat_via_cli_backend("first"))

    clone = copy.deepcopy(agent)

    assert asyncio.run(clone._chat_via_cli_backend("next")) == "ok"
    assert clone._cli_backend.resumed == [False, True]
    assert agent._cli_backend.resumed == [False]
