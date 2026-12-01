"""chat()/achat() must delegate the turn to a configured cli_backend.

Before the fix only the unused ``_unified_chat_impl`` routed to the backend,
so ``Agent(cli_backend=...).chat()`` silently answered through the default
LLM instead.
"""

import asyncio
import threading
import warnings
from unittest.mock import AsyncMock, Mock, patch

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


@pytest.mark.parametrize("model", [None, "sonnet"])
def test_channel_clone_preserves_cli_model_choice(model):
    backend = SpyBackend()
    agent = _agent(backend, model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        clone = agent.clone_for_channel()
    assert clone.chat("banana") == "from-cli"
    assert backend.calls[0].get("model") == model


@pytest.mark.parametrize("method", ["chat", "achat"])
@pytest.mark.parametrize("cancel_when", ["before", "during_wait", "never"])
def test_cli_dispatch_honors_cancellation_and_throttling(method, cancel_when):
    backend = SpyBackend()
    agent = _agent(backend)
    token = threading.Event()

    def acquire():
        if cancel_when == "during_wait":
            token.set()

    agent._rate_limiter = Mock(acquire=Mock(side_effect=acquire),
                               acquire_async=AsyncMock(side_effect=acquire))
    if cancel_when == "before":
        token.set()

    def invoke():
        result = getattr(agent, method)("banana", cancel_token=token)
        return asyncio.run(result) if method == "achat" else result

    if cancel_when == "never":
        assert invoke() == "from-cli"
        assert len(backend.calls) == 1
    else:
        with pytest.raises(InterruptedError, match="cancelled before backend call"):
            invoke()
        assert backend.calls == []
    acquire_mock = (agent._rate_limiter.acquire_async if method == "achat"
                    else agent._rate_limiter.acquire)
    assert acquire_mock.call_count == (0 if cancel_when == "before" else 1)


@pytest.mark.parametrize("method", ["chat", "achat"])
def test_cli_reply_obeys_output_guardrail(method):
    def reject(_output):
        return False, "blocked by test guardrail"

    agent = _agent(SpyBackend(), guardrails=reject)
    result = getattr(agent, method)("banana")
    if method == "achat":
        result = asyncio.run(result)
    assert "did not pass the safety guardrail" in result
    assert agent.last_guardrail_error == "blocked by test guardrail"
    assert all(message["content"] != "from-cli" for message in agent.chat_history)


def test_agent_without_cli_backend_unchanged():
    agent = Agent(instructions="x")
    assert getattr(agent, "_cli_backend", None) is None
    with patch.object(type(agent), "_chat_impl", return_value="llm") as impl:
        assert agent.chat("hi") == "llm"
    impl.assert_called_once()
