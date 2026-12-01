"""chat()/achat() must delegate the turn to a configured cli_backend.

Before the fix only the unused ``_unified_chat_impl`` routed to the backend,
so ``Agent(cli_backend=...).chat()`` silently answered through the default
LLM instead.
"""

import asyncio
import warnings
from unittest.mock import patch

import pytest

from praisonaiagents import Agent
from praisonaiagents.cli_backend.protocols import CliBackendResult


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


class SpyBackend:
    def __init__(self):
        self.calls = []

    async def execute(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, **kwargs})
        return CliBackendResult(content="from-cli")

    async def stream(self, prompt, **kwargs):  # pragma: no cover - protocol shape
        yield None


def _no_llm(*a, **k):
    raise AssertionError("LLM path must not run when cli_backend is set")


def _agent(backend, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        agent = Agent(instructions="one word", cli_backend=backend, **kw)
    # Never reach a real LLM, with or without the fix.
    agent._chat_impl = _no_llm
    agent._achat_impl = _no_llm
    return agent


def test_chat_delegates_to_cli_backend():
    backend = SpyBackend()
    agent = _agent(backend)
    assert agent.chat("banana") == "from-cli"
    assert len(backend.calls) == 1
    assert backend.calls[0]["prompt"] == "banana"


def test_achat_delegates_to_cli_backend():
    backend = SpyBackend()
    agent = _agent(backend)
    assert asyncio.run(agent.achat("banana")) == "from-cli"
    assert len(backend.calls) == 1


def test_chat_inside_running_loop_delegates():
    backend = SpyBackend()
    agent = _agent(backend)

    async def inner():
        return agent.chat("banana")

    assert asyncio.run(inner()) == "from-cli"
    assert len(backend.calls) == 1


def test_explicit_model_is_passed_to_backend():
    backend = SpyBackend()
    agent = _agent(backend, llm="sonnet")
    agent.chat("banana")
    assert backend.calls[0].get("model") == "sonnet"


def test_default_model_is_not_passed_to_backend():
    # The SDK's default (e.g. gpt-4o-mini) means nothing to a CLI backend;
    # the backend keeps its own default.
    backend = SpyBackend()
    agent = _agent(backend)
    agent.chat("banana")
    assert "model" not in backend.calls[0]


def test_agent_without_cli_backend_unchanged():
    agent = Agent(instructions="x")
    assert getattr(agent, "_cli_backend", None) is None
    with patch.object(type(agent), "_chat_impl", return_value="llm") as impl:
        assert agent.chat("hi") == "llm"
    impl.assert_called_once()
