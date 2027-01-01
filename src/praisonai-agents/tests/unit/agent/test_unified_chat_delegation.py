"""Tests verifying deprecated ``unified_chat`` / ``unified_achat`` delegate to ``chat`` / ``achat``.

Issue #2644 / DUP-ENG1-11: the deprecated ``UnifiedExecutionMixin`` chat entry
points must emit ``DeprecationWarning`` and delegate to ``Agent.chat`` /
``Agent.achat`` so they share the exact same tool-execution loop, conversation
history, and parameter handling instead of maintaining a divergent copy.
"""

import asyncio
import json
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, patch

import pytest

from praisonaiagents import Agent
from praisonaiagents.cli_backend import CliBackendResult
from praisonaiagents.runtime.config import AgentRuntimeConfig
from praisonaiagents.runtime.registry import register_runtime, unregister_runtime


@pytest.fixture(autouse=True)
def _isolate_home_and_cwd(monkeypatch, tmp_path):
    """Isolate PRAISONAI_HOME and CWD for every test in this module."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _make_stub_server(reply_fn):
    """Spin up a local loopback OpenAI-compatible stub server."""

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            length = int(self.headers.get("content-length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            body = json.dumps(reply_fn(payload)).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture
def stub_openai_env(monkeypatch, tmp_path):
    """Provide a helper that starts a stub OpenAI server and pins env vars."""
    servers = []

    def _start(reply_fn):
        server = _make_stub_server(reply_fn)
        servers.append(server)
        base = f"http://127.0.0.1:{server.server_address[1]}/v1"
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
        monkeypatch.setenv("OPENAI_BASE_URL", base)
        monkeypatch.setenv("OPENAI_API_BASE", base)
        monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
        return base

    yield _start
    for server in servers:
        server.shutdown()


def _simple_completion(content: str) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }


def _tool_or_final_completion(payload: dict) -> dict:
    messages = payload.get("messages", [])
    tool_msgs = [m for m in messages if m.get("role") == "tool"]
    if not tool_msgs:
        return {
            "id": "chatcmpl-tool",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_double_1",
                                "type": "function",
                                "function": {
                                    "name": "double_number",
                                    "arguments": json.dumps({"n": 21}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
    tool_output = tool_msgs[-1].get("content", "")
    return _simple_completion(f"Result is {tool_output}")


def test_unified_chat_emits_deprecation_and_delegates_to_chat():
    agent = Agent(name="u", instructions="be helpful", output="silent")
    with patch.object(agent, "chat", return_value="delegated-sync") as mock_chat:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = agent.unified_chat("hello", temperature=0.2, stream=False)

    assert result == "delegated-sync"
    mock_chat.assert_called_once_with("hello", temperature=0.2, stream=False)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    assert "UnifiedExecutionMixin" in str(dep[0].message)
    assert dep[0].filename == __file__


@pytest.mark.asyncio
async def test_unified_achat_emits_deprecation_and_delegates_to_achat():
    agent = Agent(name="u", instructions="be helpful", output="silent")
    with patch.object(
        agent, "achat", new_callable=AsyncMock, return_value="delegated-async"
    ) as mock_achat:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = await agent.unified_achat("hello", temperature=0.2, stream=False)

    assert result == "delegated-async"
    mock_achat.assert_awaited_once_with("hello", temperature=0.2, stream=False)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    assert "UnifiedExecutionMixin" in str(dep[0].message)
    assert dep[0].filename == __file__


@pytest.mark.asyncio
async def test_unified_chat_impl_delegates_to_achat():
    agent = Agent(name="u", instructions="be helpful", output="silent")
    with patch.object(
        agent, "achat", new_callable=AsyncMock, return_value="via-achat"
    ) as mock_achat:
        result = await agent._unified_chat_impl("hello", temperature=0.3, stream=False)

    assert result == "via-achat"
    mock_achat.assert_awaited_once_with("hello", temperature=0.3, stream=False)


@pytest.mark.parametrize("route", ["openai_client", "custom_llm"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unified_chat_updates_history_like_chat_and_achat(stub_openai_env, route, mode):
    seen_messages = []

    def _reply(payload):
        seen_messages.append(payload.get("messages", []))
        return _simple_completion(f"turn-{len(seen_messages)}")

    base = stub_openai_env(_reply)
    llm_kwargs = (
        {"llm": "gpt-4o-mini"}
        if route == "openai_client"
        else {"llm": "openai/local-model", "base_url": base, "api_key": "x"}
    )
    agent = Agent(name="hist", instructions="be concise", output="silent", **llm_kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if mode == "sync":
            first = agent.unified_chat("first question", stream=False)
            second = agent.unified_chat("second question", stream=False)
        else:
            first = asyncio.run(agent.unified_achat("first question", stream=False))
            second = asyncio.run(agent.unified_achat("second question", stream=False))

    assert first == "turn-1"
    assert second == "turn-2"
    assert agent.chat_history == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "turn-1"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "turn-2"},
    ]
    # Second request must include the prior turn from chat_history.
    assert any(m.get("content") == "first question" for m in seen_messages[1])
    assert any(m.get("content") == "turn-1" for m in seen_messages[1])


@pytest.mark.parametrize("route", ["openai_client", "custom_llm"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_unified_chat_executes_tools_like_chat_and_achat(stub_openai_env, route, mode):
    tool_calls = []

    def double_number(n: int) -> str:
        """Double an integer."""
        tool_calls.append(n)
        return str(n * 2)

    base = stub_openai_env(_tool_or_final_completion)
    llm_kwargs = (
        {"llm": "gpt-4o-mini"}
        if route == "openai_client"
        else {"llm": "openai/local-model", "base_url": base, "api_key": "x"}
    )
    agent = Agent(
        name="tool-user",
        instructions="use double_number",
        tools=[double_number],
        output="silent",
        **llm_kwargs,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        if mode == "sync":
            result = agent.unified_chat("double 21", stream=False)
        else:
            result = asyncio.run(agent.unified_achat("double 21", stream=False))

    assert tool_calls == [21]
    assert "42" in (result or "")
    assert any(
        m.get("role") == "user" and m.get("content") == "double 21"
        for m in agent.chat_history
    )
    assert any(
        m.get("role") == "assistant" and "42" in str(m.get("content", ""))
        for m in agent.chat_history
    )


class _StubTurnRuntime:
    """Minimal registered runtime for verifying ``_runtime_config`` turn routing."""

    async def execute(self, prompt, **kwargs):
        return CliBackendResult(content=f"runtime:{prompt}")

    async def stream(self, prompt, **kwargs):
        yield None


@pytest.fixture
def registered_turn_runtime():
    name = "test-unified-delegation-runtime"
    register_runtime(name, _StubTurnRuntime)
    yield name
    unregister_runtime(name)


def test_unified_chat_routes_via_runtime_config(registered_turn_runtime):
    agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")
    agent._provider_runtime_configs = {
        "openai": AgentRuntimeConfig(runtime=registered_turn_runtime)
    }

    with patch.object(agent, "chat", side_effect=AssertionError("chat must not run")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = agent.unified_chat("ping")

    assert result == "runtime:ping"
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    assert dep[0].filename == __file__


@pytest.mark.asyncio
async def test_unified_achat_routes_via_runtime_config(registered_turn_runtime):
    agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")
    agent._provider_runtime_configs = {
        "openai": AgentRuntimeConfig(runtime=registered_turn_runtime)
    }

    with patch.object(
        agent, "achat", new_callable=AsyncMock, side_effect=AssertionError("achat must not run")
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = await agent.unified_achat("ping")

    assert result == "runtime:ping"
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 1
    assert dep[0].filename == __file__


@pytest.mark.asyncio
async def test_runtime_config_without_resolved_runtime_falls_back_to_chat_and_achat():
    agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")

    with (
        patch.object(
            agent, "_resolve_turn_runtime", new_callable=AsyncMock, return_value=None
        ) as mock_resolve,
        patch.object(agent, "chat", return_value="fallback-sync") as mock_chat,
        patch.object(
            agent, "achat", new_callable=AsyncMock, return_value="fallback-async"
        ) as mock_achat,
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            sync_result = agent.unified_chat("hi", stream=False)
            async_result = await agent.unified_achat("hi", stream=False)

    assert sync_result == "fallback-sync"
    assert async_result == "fallback-async"
    assert mock_resolve.await_count == 2
    mock_chat.assert_called_once_with("hi", stream=False)
    mock_achat.assert_awaited_once_with("hi", stream=False)


def test_unified_chat_runtime_binds_positional_args_beyond_prompt(registered_turn_runtime):
    """Positional args beyond ``prompt`` are bound to kwargs before ``_chat_via_runtime``."""
    agent = Agent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")
    agent._provider_runtime_configs = {
        "openai": AgentRuntimeConfig(runtime=registered_turn_runtime)
    }

    captured = {}

    async def fake_chat_via_runtime(runtime_instance, prompt, **kwargs):
        captured["prompt"] = prompt
        captured["kwargs"] = kwargs
        return f"bound:{prompt}:{kwargs.get('temperature')}"

    with patch.object(agent, "_chat_via_runtime", side_effect=fake_chat_via_runtime):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = agent.unified_chat("ping", 0.25, stream=False)

    assert result == "bound:ping:0.25"
    assert captured == {"prompt": "ping", "kwargs": {"temperature": 0.25, "stream": False}}


def test_runtime_unified_chat_keeps_positional_prompt_on_a_subclass(registered_turn_runtime):
    class CustomAgent(Agent):
        def chat(self, text, **kwargs):
            raise AssertionError("the configured runtime owns this turn")

    agent = CustomAgent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")
    agent._provider_runtime_configs = {
        "openai": AgentRuntimeConfig(runtime=registered_turn_runtime),
    }
    with patch.object(agent, "_chat_via_runtime", return_value="runtime reply") as delegated:
        with pytest.warns(DeprecationWarning):
            assert agent.unified_chat("hello") == "runtime reply"
    assert delegated.await_args.args[1] == "hello"


@pytest.mark.parametrize("method_name", ["unified_chat", "unified_achat"])
def test_runtime_unified_chat_binds_arguments_with_a_renamed_receiver(
    method_name, registered_turn_runtime
):
    class CustomAgent(Agent):
        def chat(agent, prompt, temperature=None, **kwargs):
            raise AssertionError("the configured runtime owns this turn")

    agent = CustomAgent(instructions="t", llm="gpt-4o-mini", runtime=True, output="silent")
    agent._provider_runtime_configs = {
        "openai": AgentRuntimeConfig(runtime=registered_turn_runtime),
    }
    with patch.object(agent, "_chat_via_runtime", return_value="runtime reply") as delegated:
        with pytest.warns(DeprecationWarning):
            result = getattr(agent, method_name)("hello", 0.25)
            if asyncio.iscoroutine(result):
                result = asyncio.run(result)

    assert result == "runtime reply"
    assert delegated.await_args.args[1] == "hello"
    assert delegated.await_args.kwargs == {"temperature": 0.25}
