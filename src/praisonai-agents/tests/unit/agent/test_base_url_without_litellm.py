"""base_url= with a bare model works on a base install (no litellm) through the built-in client."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.loader import clear_config_cache

_real_find_spec = importlib.util.find_spec


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    clear_config_cache()
    yield
    clear_config_cache()
    # Tests here block litellm, so the cached bundled model data is empty: drop it.
    from praisonaiagents.context import budgeter
    budgeter._bundled_model_cost.cache_clear()


@pytest.fixture
def endpoint(request):
    """A loopback OpenAI-compatible endpoint that records each request."""
    seen = []
    tool_followup = getattr(request, "param", None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            msg = {"role": "assistant", "content": "Hello from the endpoint"}
            if tool_followup and len(seen) == 1:
                msg = {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": "t1", "type": "function",
                    "function": {"name": "read_status", "arguments": "{}"},
                }]}
            elif tool_followup and (len(seen) == 2 or tool_followup == "exhausted"):
                if tool_followup == "missing-model":
                    self.send_error(404, "model not found")
                    return
                self.send_response(429)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "0.01")
                self.end_headers()
                self.wfile.write(b'{"error":{"message":"rate limit","type":"server_error","code":"429"}}')
                return
            finish = "tool_calls" if "tool_calls" in msg else "stop"
            if body.get("stream"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": body["model"],
                         "choices": [{"index": 0, "delta": msg, "finish_reason": finish}]}
                data = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                ctype = "text/event-stream"
            else:
                data = json.dumps({"id": "c", "object": "chat.completion", "created": 0, "model": body["model"],
                                   "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                ctype = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen
    finally:
        server.shutdown()
        server.server_close()


def _litellm(monkeypatch, installed: bool):
    def find_spec(name, *a, **k):
        if name == "litellm":
            return object() if installed else None
        return _real_find_spec(name, *a, **k)
    monkeypatch.setattr(importlib.util, "find_spec", find_spec)


def test_bare_model_with_base_url_uses_builtin_client_without_litellm(monkeypatch):
    _litellm(monkeypatch, installed=False)
    a = Agent(instructions="x", llm="my-model", base_url="http://127.0.0.1:9/v1", api_key="k")
    assert a._using_custom_llm is False
    assert a.llm == "my-model"
    assert a.base_url == "http://127.0.0.1:9/v1"
    assert a.api_key == "k"


def test_first_call_reaches_the_endpoint_without_litellm(monkeypatch, endpoint):
    url, seen = endpoint
    _litellm(monkeypatch, installed=False)
    monkeypatch.setitem(sys.modules, "litellm", None)  # any import of litellm fails
    a = Agent(instructions="x", llm="my-model", base_url=url, api_key="k", output="silent")
    assert a.start("Say hello") == "Hello from the endpoint"
    assert seen and seen[0]["path"] == "/v1/chat/completions"
    assert seen[0]["auth"] == "Bearer k"
    assert seen[0]["body"]["model"] == "my-model"


def test_litellm_installed_keeps_the_llm_route(monkeypatch):
    _litellm(monkeypatch, installed=True)
    a = Agent(instructions="x", llm="my-model", base_url="http://127.0.0.1:9/v1")
    assert a._using_custom_llm is True


@pytest.mark.parametrize("kwargs", [
    {"llm": "ollama/llama3"},
    {"llm": {"model": "my-model"}},
    {"llm": "my-model", "reasoning_effort": "high"},
])
def test_llm_route_only_settings_keep_the_llm_route(monkeypatch, kwargs):
    _litellm(monkeypatch, installed=False)
    a = Agent(instructions="x", base_url="http://127.0.0.1:9/v1", **kwargs)
    assert a._using_custom_llm is True


def test_first_call_without_an_api_key(monkeypatch, endpoint):
    url, seen = endpoint
    _litellm(monkeypatch, installed=False)
    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    a = Agent(instructions="x", llm="my-model", base_url=url, output="silent")
    assert a.start("Say hello") == "Hello from the endpoint"
    assert seen[0]["body"]["model"] == "my-model"


def test_no_llm_uses_a_bare_default_model(monkeypatch):
    _litellm(monkeypatch, installed=False)
    monkeypatch.setattr(Agent, "_get_default_model", classmethod(lambda cls: "my-default"))
    a = Agent(instructions="x", base_url="http://127.0.0.1:9/v1")
    assert a._using_custom_llm is False
    assert a.llm == "my-default"


def test_no_llm_with_a_provider_default_keeps_the_llm_route(monkeypatch):
    _litellm(monkeypatch, installed=False)
    monkeypatch.setattr(Agent, "_get_default_model", classmethod(lambda cls: "anthropic/claude-x"))
    a = Agent(instructions="x", base_url="http://127.0.0.1:9/v1")
    assert a._using_custom_llm is True


@pytest.mark.parametrize("auth, option", [
    ("codex", None),
    (None, "web_search"),
    (None, "web_fetch"),
    (None, "prompt_caching"),
    (None, "claude_memory"),
])
def test_auth_and_llm_only_options_keep_the_llm_route(monkeypatch, auth, option):
    from praisonaiagents.config.agent_init import resolve_agent_llm_init_params
    _litellm(monkeypatch, installed=False)
    options = {"metrics": False, "max_iter": 10}
    if option:
        options[option] = True
    resolved = resolve_agent_llm_init_params(
        "my-model", "http://127.0.0.1:9/v1", None, auth, options, lambda: "unused")
    assert resolved is not None and resolved[0] == "my-model"


@pytest.mark.asyncio
async def test_first_async_call_reaches_the_endpoint_without_litellm(monkeypatch, endpoint):
    url, seen = endpoint
    _litellm(monkeypatch, installed=False)
    monkeypatch.setitem(sys.modules, "litellm", None)
    a = Agent(instructions="x", llm="my-model", base_url=url, api_key="k", output="silent")
    assert await a.astart("Say hello") == "Hello from the endpoint"
    assert seen and seen[0]["auth"] == "Bearer k"


def test_every_llm_option_is_either_shared_or_llm_route_only():
    """A new LLM-only option must join _LLM_ROUTE_ONLY_OPTIONS, or a base install
    would accept it and silently ignore it."""
    from praisonaiagents.config.agent_init import _LLM_ROUTE_ONLY_OPTIONS
    shared = {"metrics", "max_iter", "max_retries"}  # honoured by both routes
    a = Agent(instructions="x", reasoning_effort="high", retry=False)
    unknown = set(a._llm_option_kwargs) - shared - set(_LLM_ROUTE_ONLY_OPTIONS)
    assert not unknown, f"classify these options: {sorted(unknown)}"


def test_auth_profiles_keep_explicit_endpoint(monkeypatch):
    from praisonaiagents.config import LLMConfig

    _litellm(monkeypatch, installed=False)
    url = "http://127.0.0.1:9/v1"
    model = LLMConfig(model="my-model", base_url=url,
                      auth_profiles=[{"provider": "openai", "api_key": "test"}])
    agent = Agent(instructions="x", model=model, output="silent")
    for instance in (agent, agent.clone_for_channel()):
        assert instance._using_custom_llm is True
        assert instance._llm_init_params["base_url"] == url


@pytest.mark.parametrize("endpoint,retry,recovers", [
    ("tool-followup", {"max_retries": 1, "base_delay": 2, "max_delay": 4, "jitter_ratio": 0.25}, True),
    ("exhausted", {"max_retries": 1}, False),
    ("tool-followup", False, False),
], indirect=["endpoint"])
@pytest.mark.parametrize("mode", ["sync", "async", "sync-stream", "async-stream", "verbose"])
def test_native_tool_retry_never_replays_the_turn(monkeypatch, endpoint, retry, recovers, mode):
    import asyncio
    from unittest.mock import Mock
    from openai import RateLimitError
    from praisonaiagents.agent import retry_utils

    backoff = Mock(return_value=0.01)
    monkeypatch.setattr(retry_utils, "jittered_backoff", backoff)

    url, seen = endpoint
    monkeypatch.setitem(sys.modules, "litellm", None)
    calls = []

    def read_status() -> str:
        """Read current status."""
        calls.append(1)
        return "ready"

    agent = Agent(instructions="x", model="my-model", base_url=url, api_key="k",
                  tools=[read_status], retry=retry, output="verbose" if mode == "verbose" else "silent")
    if mode == "sync-stream" and not recovers:
        with pytest.raises(RateLimitError):
            list(agent.start("check status", stream=True))
    else:
        if mode == "sync-stream":
            result = "".join(agent.start("check status", stream=True))
        elif mode in ("sync", "verbose"):
            result = agent.start("check status", stream=False)
        else:
            result = asyncio.run(agent.astart("check status", stream=mode == "async-stream"))
        assert result == ("Hello from the endpoint" if recovers else None)
    if recovers:
        backoff.assert_called_once_with(0, base_delay=2, max_delay=4, jitter_ratio=0.25)
    assert len(calls) == 1
    assert len(seen) == (3 if retry else 2)
    if retry:
        assert seen[1]["body"]["messages"] == seen[2]["body"]["messages"]
    assert all(not any(key.startswith("_") for key in req["body"]) for req in seen)


@pytest.mark.parametrize("endpoint", ["tool-followup"], indirect=True)
def test_stream_cancellation_during_retry_slot_wait(monkeypatch, endpoint):
    from unittest.mock import Mock

    url, seen = endpoint
    monkeypatch.setitem(sys.modules, "litellm", None)
    stop = threading.Event()

    def read_status() -> str:
        """Read current status."""
        return "ready"

    agent = Agent(instructions="x", model="my-model", base_url=url, api_key="k",
                  tools=[read_status], retry={"max_retries": 1, "base_delay": 0.01}, output="silent")
    # The initial request gets its slot immediately. Stop while the retry waits.
    agent._rate_limiter = Mock()
    agent._rate_limiter.acquire.side_effect = lambda: stop.set() if len(seen) == 2 else None
    with pytest.raises(InterruptedError):
        list(agent.iter_stream("check status", cancel_token=stop))
    assert stop.is_set()
    assert len(seen) == 2


@pytest.mark.asyncio
async def test_cancel_during_final_backoff_sleep(monkeypatch):
    import asyncio

    stop = threading.Event()

    async def cancel_on_sleep(_seconds):
        stop.set()

    agent = Agent(instructions="x", model="my-model", base_url="http://127.0.0.1:9/v1",
                  retry={"max_retries": 1}, output="silent")
    monkeypatch.setattr(agent, "_followup_delay", lambda *_: 0.01)
    monkeypatch.setattr(asyncio, "sleep", cancel_on_sleep)
    with pytest.raises(InterruptedError):
        await agent._wait_for_followup(RuntimeError("retry"), 0, stop)


def test_overlapping_turns_have_separate_replay_guards(monkeypatch):
    from contextvars import copy_context
    from praisonaiagents.agent.chat_mixin import _enter_turn, _exit_turn
    from praisonaiagents.errors import LLMError

    _litellm(monkeypatch, installed=False)
    agent = Agent(instructions="x", model="my-model", base_url="http://127.0.0.1:9/v1", output="silent")
    one, two = copy_context(), copy_context()
    first = one.run(_enter_turn, agent, None)
    second = two.run(_enter_turn, agent, None)
    try:
        one.run(agent._record_turn_tool, "read_status")
        with pytest.raises(LLMError):
            one.run(agent._prevent_endpoint_tool_replay, 0, RuntimeError("failed"))
        two.run(agent._prevent_endpoint_tool_replay, 0, RuntimeError("failed"))
    finally:
        one.run(_exit_turn, agent, first)
        two.run(_exit_turn, agent, second)


@pytest.mark.parametrize("endpoint", ["missing-model"], indirect=True)
def test_stream_post_tool_404_keeps_original_error_and_does_not_replay(monkeypatch, endpoint):
    from openai import NotFoundError

    url, seen = endpoint
    monkeypatch.setitem(sys.modules, "litellm", None)
    calls = []

    def read_status() -> str:
        """Read current status."""
        calls.append(1)
        return "ready"

    agent = Agent(instructions="x", model="my-model", base_url=url, api_key="k",
                  tools=[read_status], retry=False, output="silent")
    with pytest.raises(NotFoundError) as caught:
        list(agent.start("check status", stream=True))
    assert len(calls) == 1 and len(seen) == 2
    if hasattr(caught.value, "add_note"):
        assert any("model is available" in note for note in caught.value.__notes__)
