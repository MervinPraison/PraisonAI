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
from praisonaiagents.config.feature_configs import OutputConfig, TemplateConfig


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
    agent._chat_completion = _no_llm
    agent._achat_completion = _no_llm
    return agent


def test_chat_delegates_to_cli_backend():
    backend = SpyBackend()
    agent = _agent(backend)
    assert agent.chat("banana") == "from-cli"
    assert len(backend.calls) == 1
    assert backend.calls[0]["prompt"] == "banana"
    assert backend.calls[0]["system_prompt"] == agent.system_prompt


def test_achat_delegates_to_cli_backend():
    backend = SpyBackend()
    agent = _agent(backend)
    assert asyncio.run(agent.achat("banana")) == "from-cli"
    assert len(backend.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["chat", "achat"])
@pytest.mark.parametrize("use_system_prompt", [True, False])
async def test_cli_backend_applies_templates_and_keeps_raw_history(
    monkeypatch, method, use_system_prompt,
):
    monkeypatch.setenv("PRAISONAI_APPEND_SYSTEM_PROMPT", "Keep it concise.")
    backend = SpyBackend()
    agent = _agent(
        backend,
        output=OutputConfig(template="Fallback format"),
        templates=TemplateConfig(
            system="You are a science teacher.",
            prompt="Explain simply: {input}",
            response="Use bullets." if use_system_prompt else None,
            use_system_prompt=use_system_prompt,
        ),
    )
    question = "Why is the sky blue?"
    result = getattr(agent, method)(question, attachments=["sky.png"])
    if method == "achat":
        result = await result

    assert result == "from-cli"
    call, = backend.calls
    assert call["prompt"].startswith(f"Explain simply: {question}\n\n")
    expected_format = "Use bullets." if use_system_prompt else "Fallback format"
    assert call["prompt"].endswith(expected_format)
    expected_system = "You are a science teacher.\n\nKeep it concise."
    assert call["system_prompt"] == (expected_system if use_system_prompt else None)
    assert call["images"] == ["sky.png"]
    assert agent.chat_history == [
        {"role": "user", "content": question},
        {"role": "assistant", "content": "from-cli"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry_point", ["arun", "astart"])
async def test_async_run_with_planning_preserves_cli_backend(entry_point):
    backend = SpyBackend()
    agent = _agent(backend, planning=True)
    agent._get_planning_agent = Mock(side_effect=AssertionError("local planner was used"))

    assert await getattr(agent, entry_point)("banana") == "from-cli"
    assert [call["prompt"] for call in backend.calls] == ["banana"]
    agent._get_planning_agent.assert_not_called()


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
@pytest.mark.parametrize("model", [None, "anthropic/claude-sonnet-4-5"])
def test_cli_dispatch_honors_cancellation_and_throttling(method, cancel_when, model):
    backend = SpyBackend()
    agent = _agent(backend, model=model)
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
        with pytest.raises(InterruptedError, match="Agent chat cancelled"):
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


@pytest.mark.parametrize("method", ["chat", "achat"])
@pytest.mark.parametrize("block", [False, True])
def test_cli_uses_chat_run_lifecycle(method, block):
    from praisonaiagents import MemoryConfig
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    registry = HookRegistry()
    if block:
        registry.register_function(HookEvent.BEFORE_AGENT, lambda _: HookResult.block("blocked"))
    backend = SpyBackend()
    db = Mock()
    db.on_agent_start.return_value = []
    agent = _agent(backend, hooks=registry, memory=MemoryConfig(db=db, user_id="test"))
    result = getattr(agent, method)("banana")
    if method == "achat":
        result = asyncio.run(result)

    assert result == (None if block else "from-cli")
    assert len(backend.calls) == (0 if block else 1)
    assert db.on_run_start.call_count == 1
    assert db.on_run_end.call_count == 1
    assert db.on_run_end.call_args.kwargs["status"] == ("error" if block else "completed")


@pytest.mark.parametrize("method", ["chat", "achat"])
def test_cli_reply_uses_requested_output_model(method):
    from pydantic import BaseModel

    class Reply(BaseModel):
        fruit: str

    backend = SpyBackend()
    agent = _agent(backend)
    with patch.object(backend, "execute", AsyncMock(
        return_value=CliBackendResult(content='{"fruit":"banana"}'),
    )):
        result = getattr(agent, method)("banana", output_pydantic=Reply)
        if method == "achat":
            result = asyncio.run(result)
    assert result == Reply(fruit="banana")


def test_agent_without_cli_backend_unchanged():
    agent = Agent(instructions="x")
    assert getattr(agent, "_cli_backend", None) is None
    with patch.object(type(agent), "_chat_impl", return_value="llm") as impl:
        assert agent.chat("hi") == "llm"
    impl.assert_called_once()
