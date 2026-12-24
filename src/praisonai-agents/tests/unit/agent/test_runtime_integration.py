"""Tests for Agent integration with runtime capability system."""

import asyncio
import warnings

import pytest

from praisonaiagents.agent.agent import Agent
from praisonaiagents.cli_backend import CliBackendResult
from praisonaiagents.config.feature_configs import RuntimeConfig
from praisonaiagents.runtime.config import AgentRuntimeConfig
from praisonaiagents.runtime.registry import register_runtime, unregister_runtime


def test_agent_runtime_integration():
    """Test Agent constructor with runtime parameter."""
    agent = Agent(instructions="Test agent")
    assert agent._runtime_config is None

    agent = Agent(instructions="Test agent", runtime=True)
    assert agent._runtime_config is not None
    assert agent._runtime_config.required_capabilities is None

    agent = Agent(instructions="Test agent", runtime="native")
    assert agent._runtime_config is not None
    assert agent._runtime_config.preferred_runtime == "native"

    agent = Agent(
        instructions="Test agent",
        runtime={
            "required_capabilities": ["tool_loop", "basic_chat"],
            "preferred_runtime": "native",
        },
    )
    assert agent._runtime_config is not None
    assert "tool_loop" in agent._runtime_config.required_capabilities
    assert "basic_chat" in agent._runtime_config.required_capabilities

    config = RuntimeConfig(
        required_capabilities=["native_hooks", "streaming_deltas"],
        preferred_runtime="native",
    )
    agent = Agent(instructions="Test agent", runtime=config)
    assert agent._runtime_config == config

    config_no_validation = RuntimeConfig(
        required_capabilities=["native_hooks"],
        validate_on_creation=False,
    )
    agent = Agent(instructions="Test agent", runtime=config_no_validation)
    assert agent._runtime_config.validate_on_creation is False


def _runtime_warnings(caught):
    return [w for w in caught if issubclass(w.category, FutureWarning) and "runtime=" in str(w.message)]


def _reply(monkeypatch):
    """Answer every turn from the normal Python loop without a provider."""

    async def areply(self, *args, **kwargs):
        return "python loop"

    monkeypatch.setenv("OPENAI_API_KEY", "not-needed")
    monkeypatch.setattr(Agent, "_chat_completion", lambda self, *args, **kwargs: "python loop")
    monkeypatch.setattr(Agent, "_execute_unified_achat_completion", areply)


class _RegisteredRuntime:
    """Runtime with the ``execute`` method that turn delegation calls."""

    async def execute(self, prompt, **kwargs):
        return CliBackendResult(content="registered runtime")

    async def stream(self, prompt, **kwargs):
        yield None


@pytest.fixture
def registered_runtime():
    register_runtime("test-engine", _RegisteredRuntime)
    yield "test-engine"
    unregister_runtime("test-engine")


@pytest.mark.parametrize(
    "runtime",
    ["rust", {"preferred_runtime": "rust"}, RuntimeConfig(preferred_runtime="rust")],
    ids=["str", "dict", "config"],
)
def test_unknown_runtime_warns_once_per_agent_and_turns_still_work(monkeypatch, runtime):
    _reply(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=runtime)
        assert agent.chat("hi", stream=False) == "python loop"
        assert asyncio.run(agent.achat("hi", stream=False)) == "python loop"
        found = _runtime_warnings(caught)
        assert len(found) == 1
        Agent(instructions="t", llm="gpt-4o-mini", runtime=runtime)

    message = str(found[0].message)
    assert "runtime='rust'" in message
    assert "normal Python engine runs instead" in message
    assert "later release will refuse it" in message
    assert found[0].filename == __file__  # points at the caller, not the SDK
    assert len(_runtime_warnings(caught)) == 2  # the second agent is told too


@pytest.mark.parametrize("runtime", ["plugin-harness", "reduced"])
def test_harness_warns_that_only_the_capability_check_uses_it(runtime):
    with pytest.warns(FutureWarning, match="runtime='plugin-harness'.*only used to check required_capabilities"):
        Agent(instructions="t", runtime=runtime)


def test_registered_name_warns_because_no_turn_reads_it(monkeypatch, registered_runtime):
    _reply(monkeypatch)
    with pytest.warns(FutureWarning, match="runtime='test-engine'"):
        agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=registered_runtime)
    assert agent.chat("hi", stream=False) == "python loop"


def test_warning_names_the_backend_that_runs_instead():
    with pytest.warns(FutureWarning, match="the configured cli_backend= runs instead"):
        Agent(instructions="t", runtime="rust", cli_backend=_RegisteredRuntime())
    with pytest.warns(FutureWarning, match="the configured backend= runs instead"):
        Agent(instructions="t", runtime="rust", backend=_RegisteredRuntime())


def test_cli_backend_deprecation_does_not_send_users_to_runtime():
    with pytest.warns(DeprecationWarning, match="cli_backend.*v2.0.0. It has no replacement yet: 'runtime=' does not run"):
        Agent(instructions="t", cli_backend=_RegisteredRuntime())


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"runtime": True},
        {"runtime": "native"},
        {"runtime": " NATIVE "},
        {"runtime": "praisonai"},
        {"runtime": {"required_capabilities": ["tool_loop"]}},
    ],
    ids=["none", "true", "native", "native-spelling", "praisonai", "capabilities"],
)
def test_runtime_that_is_honoured_does_not_warn(monkeypatch, kwargs):
    _reply(monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        agent = Agent(instructions="t", llm="gpt-4o-mini", **kwargs)
        assert agent.chat("hi", stream=False) == "python loop"
    assert _runtime_warnings(caught) == []


def test_registered_runtime_that_is_used_does_not_warn(registered_runtime):
    """Per-provider routing on the unified path is the one place a runtime runs."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=True)
        agent._provider_runtime_configs = {"openai": AgentRuntimeConfig(runtime=registered_runtime)}
        assert asyncio.run(agent._unified_chat_impl("hi")) == "registered runtime"
    assert _runtime_warnings(caught) == []
