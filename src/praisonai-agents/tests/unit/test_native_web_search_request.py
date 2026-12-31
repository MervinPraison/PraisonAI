"""Agent(web=...) must put a web search into the request that is sent."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent, CachingConfig, WebConfig
from praisonaiagents.config import agent_init
from praisonaiagents.tools import image_part, multimodal_content
from praisonaiagents.llm import _litellm_loader
from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.model_capabilities import supports_web_search
from praisonaiagents.llm.openai_client import OpenAIClient

SEARCH = WebConfig(search=True, fetch=False)


@pytest.fixture(autouse=True)
def the_real_litellm(monkeypatch, tmp_path):
    """A test that puts a stand-in LiteLLM in sys.modules can leave it, or its answers, cached."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))  # no settings of the developer
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_MODEL_NAME", raising=False)
    monkeypatch.setattr(_litellm_loader, "_litellm_module", None)
    monkeypatch.setattr(_litellm_loader, "_litellm_import_attempted", False)
    supports_web_search.cache_clear()
    yield
    supports_web_search.cache_clear()


@pytest.fixture
def requests_seen(monkeypatch):
    seen = []

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path.rsplit("/v1/", 1)[-1], body))
            asks = [tool["name"] for tool in body.get("tools") or () if tool.get("name") == "add"]
            if asks and "function_call_output" not in json.dumps(body):
                answer = {"id": "r0", "object": "response", "created_at": 1, "status": "completed", "model": "m",
                          "output": [{"type": "message", "id": "m0", "role": "assistant", "status": "completed",
                                      "content": [{"type": "output_text", "text": "Let me add. ", "annotations": []}]},
                                     {"type": "function_call", "id": "f1", "call_id": "c1", "name": "add",
                                      "arguments": '{"a": 1, "b": 2}', "status": "completed"}],
                          "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
            elif self.path.endswith("/responses"):
                answer = {"id": "r1", "object": "response", "created_at": 1, "status": "completed", "model": "m",
                          "output": [
                              {"type": "web_search_call", "id": "w1", "status": "completed",
                               "action": {"type": "search", "query": "q"}},
                              {"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                               "content": [{"type": "output_text", "text": "PONG", "annotations": []}]}],
                          "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}
            else:
                answer = {"id": "c1", "object": "chat.completion", "created": 1, "model": "m",
                          "choices": [{"index": 0, "finish_reason": "stop",
                                       "message": {"role": "assistant", "content": "PONG"}}],
                          "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):  # LiteLLM reads both
        monkeypatch.setenv(name, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    # The loopback server stands in for OpenAI itself.
    monkeypatch.setattr(agent_init, "_env_names_another_server", lambda: False)
    yield seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("model", ["gpt-6-luna", "openai/gpt-6-luna", {"model": "gpt-6-luna"}])
def test_openai_model_gets_the_web_search_tool(requests_seen, model):
    agent = Agent(instructions="x", model=model, web=SEARCH)
    assert agent.tools == []
    assert "PONG" in agent.chat("hi", stream=False)
    path, body = requests_seen[0]
    assert path == "responses"
    assert body["tools"] == [{"type": "web_search"}]


def test_a_stream_with_function_tools_keeps_the_search(requests_seen):
    ran = []

    def add(a: int, b: int) -> int:
        """Add two numbers."""
        ran.append((a, b))
        return a + b

    agent = Agent(instructions="x", model="gpt-6-luna", web=SEARCH, tools=[add])
    assert "".join(agent.iter_stream("hi")) == "Let me add. PONG"
    assert ran == [(1, 2)]
    assert [path for path, _ in requests_seen] == ["responses", "responses"]
    for _, body in requests_seen:
        assert [tool["type"] for tool in body["tools"]] == ["function", "web_search"]
    assert [message["role"] for message in agent.chat_history] == ["user", "assistant", "tool", "assistant"]


@pytest.mark.parametrize("model", ["gpt-5-search-api", "openai/gpt-5-search-api"])
def test_search_model_uses_chat_completions(requests_seen, model):
    Agent(instructions="x", model=model, web=SEARCH).chat("hi", stream=False)
    path, body = requests_seen[0]
    assert path == "chat/completions"
    assert body["web_search_options"] == {"search_context_size": "medium"}
    assert OpenAIClient._supports_responses_api(model) is False


def test_no_web_means_no_search_and_no_litellm_route(requests_seen):
    agent = Agent(instructions="x", model="gpt-6-luna")
    assert agent._using_custom_llm is False
    agent.chat("hi", stream=False)
    assert "tools" not in requests_seen[0][1]
    assert "web_search_options" not in requests_seen[0][1]


def test_model_without_native_search_keeps_the_search_function():
    agent = Agent(instructions="x", model="gpt-4o-mini", web=SEARCH)
    assert [tool.__name__ for tool in agent.tools] == ["internet_search"]
    assert agent._using_custom_llm is False


def test_container_default_model_keeps_the_search(requests_seen):
    agent = Agent(instructions="x", web=SEARCH)
    agent._apply_default_llm("gpt-5")
    agent.chat("hi", stream=False)
    assert requests_seen[0][1]["tools"] == [{"type": "web_search"}]


def test_search_tool_stands_beside_functions_and_is_added_once():
    llm = LLM(model="openai/gpt-6-luna", web_search=True)
    own = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}]
    message = [{"role": "user", "content": "hi"}]
    params = llm._build_responses_params(message, tools=own)
    assert [tool["type"] for tool in params["tools"]] == ["function", "web_search"]
    assert len(own) == 1
    hosted = [{"type": "web_search", "search_context_size": "low"}]
    assert llm._build_responses_params(message, tools=hosted)["tools"] == hosted


def test_search_options_reach_the_responses_tool():
    llm = LLM(model="openai/gpt-6-luna", web_search={
        "search_context_size": "high",
        "user_location": {"type": "approximate", "approximate": {"country": "GB"}},
    })
    tool = llm._build_responses_params([{"role": "user", "content": "hi"}])["tools"][0]
    assert tool == {"type": "web_search", "search_context_size": "high",
                    "user_location": {"type": "approximate", "country": "GB"}}


def test_model_dict_keeps_the_agent_options():
    claude = {"model": "anthropic/claude-sonnet-4-5", "max_tokens": 100}
    agent = Agent(instructions="x", model=claude, web=WebConfig(search=False, fetch=True),
                  caching=CachingConfig(prompt_caching=True))
    assert agent._llm_init_params["web_fetch"] is True
    assert agent._llm_init_params["prompt_caching"] is True
    assert "web_fetch" not in claude
    agent = Agent(instructions="x", model={"model": "openai/gpt-6-luna", "web_search": False}, web=SEARCH)
    assert agent._llm_init_params["web_search"] is False


@pytest.mark.parametrize("how", ["iter_stream", "achat"])
def test_a_call_without_function_tools_keeps_the_search(requests_seen, how):
    agent = Agent(instructions="x", model="gpt-6-luna", web=SEARCH)
    if how == "achat":
        answer = asyncio.run(agent.achat("hi", stream=False))
    else:
        answer = "".join(agent.iter_stream("hi"))
    assert "PONG" in answer
    path, body = requests_seen[0]
    assert path == "responses"
    assert body["tools"] == [{"type": "web_search"}]


def test_a_server_named_by_the_environment_keeps_the_built_in_client(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    assert Agent(instructions="x", model="gpt-6-luna", web=SEARCH)._using_custom_llm is False
    assert Agent(instructions="x", model="openai/gpt-6-luna", web=SEARCH)._using_custom_llm is True
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    assert Agent(instructions="x", model="gpt-6-luna", web=SEARCH)._using_custom_llm is True


@pytest.mark.parametrize("how", ["chat", "achat"])
def test_an_image_from_a_tool_reaches_the_model_on_this_route(requests_seen, how):
    def add(a: int, b: int):
        """Draw two numbers."""
        return multimodal_content(image_part(b"\x89PNG\r\n\x1a\n" + b"0" * 16, mime="image/png"))

    agent = Agent(instructions="x", model="gpt-6-luna", web=SEARCH, tools=[add])
    if how == "achat":
        asyncio.run(agent.achat("hi", stream=False))
    else:
        agent.chat("hi", stream=False)
    assert "input_image" in json.dumps(requests_seen[1][1]["input"])
