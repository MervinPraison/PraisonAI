"""chat(), achat() and iter_stream() share one BEFORE_AGENT input and prompt-update path."""

import asyncio
import warnings
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliBackendResult
from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


class SpyBackend:
    def __init__(self):
        self.prompts = []

    async def execute(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return CliBackendResult(content="ok")

    async def stream(self, prompt, **kwargs):  # pragma: no cover - protocol shape
        yield None


def agent_tool():
    """Configured on the agent."""


def call_tool():
    """Passed for one call."""


def _agent_with_hook():
    seen = []

    def hook(data):
        seen.append((data.prompt, list(data.tools_available)))
        return HookResult(decision="allow", modified_input={"prompt": "rewritten"})

    registry = HookRegistry()
    registry.register_function(HookEvent.BEFORE_AGENT, hook)
    backend = SpyBackend()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        agent = Agent(instructions="x", cli_backend=backend, hooks=registry, tools=[agent_tool])
    return agent, backend, seen


@pytest.mark.parametrize("method", ["chat", "achat"])
def test_chat_paths_report_per_call_tools_and_apply_rewrite(method):
    agent, backend, seen = _agent_with_hook()
    call = getattr(agent, method)("original", tools=[call_tool])
    if method == "achat":
        call = asyncio.run(call)
    assert seen == [("original", ["call_tool"])]
    assert backend.prompts == ["rewritten"]


@pytest.mark.parametrize("method", ["chat", "achat"])
def test_chat_paths_fall_back_to_agent_tools(method):
    agent, _, seen = _agent_with_hook()
    call = getattr(agent, method)("original")
    if method == "achat":
        asyncio.run(call)
    assert seen == [("original", ["agent_tool"])]


@pytest.mark.parametrize("method", ["chat", "achat"])
def test_chat_paths_report_no_tools_for_an_empty_override(method):
    agent, _, seen = _agent_with_hook()
    call = getattr(agent, method)("original", tools=[])
    if method == "achat":
        asyncio.run(call)
    assert seen == [("original", [])]


def test_iter_stream_uses_shared_before_agent_path(monkeypatch):
    agent, _, seen = _agent_with_hook()
    impl = Mock(return_value=iter(["chunk"]))
    monkeypatch.setattr(agent, "_start_stream_impl", impl)
    assert list(agent.iter_stream("original", tools=[call_tool])) == ["chunk"]
    assert seen == [("original", ["call_tool"])]
    assert impl.call_args.args[0] == "rewritten"
