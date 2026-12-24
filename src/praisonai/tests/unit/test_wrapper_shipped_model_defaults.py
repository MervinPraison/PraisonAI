"""Shipped wrapper defaults must send requests that the default model accepts."""

import asyncio
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType, SimpleNamespace

import pytest
import yaml

MODEL = "gpt-6-luna"


@pytest.fixture
def openai_server(monkeypatch):
    """A local OpenAI server that records the path and body of every request."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append((self.path, body))
            choice = {"index": 0, "finish_reason": "stop"}
            message = {"role": "assistant", "content": "ok"}
            if self.path.endswith("/responses"):
                part = {"type": "output_text", "text": "ok", "annotations": []}
                data = json.dumps({
                    "id": "r", "object": "response", "created_at": 1, "status": "completed",
                    "model": body["model"], "parallel_tool_calls": True, "tool_choice": "auto",
                    "tools": [], "output": [{"id": "m", "type": "message", "role": "assistant",
                                             "status": "completed", "content": [part]}],
                    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                }).encode()
                content_type = "application/json"
            elif body.get("stream"):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": 1,
                         "model": body["model"], "choices": [{**choice, "delta": message}]}
                data = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                content_type = "text/event-stream"
            else:
                data = json.dumps({"id": "c", "object": "chat.completion", "created": 1,
                                   "model": body["model"], "choices": [{**choice, "message": message}],
                                   "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                             "total_tokens": 2}}).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_BASE", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME", "PRAISONAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    yield bodies
    server.shutdown()
    server.server_close()


def _assert_luna_tool_request(request):
    path, body = request
    assert body["model"] == MODEL
    assert body["tools"]
    assert "max_tokens" not in body
    if path.endswith("/chat/completions"):
        # Chat Completions runs Luna's function tools only without reasoning.
        assert body["reasoning_effort"] == "none"
    else:
        assert path.endswith("/responses")
        assert "temperature" not in body


def test_local_agent_default_sends_a_valid_tool_request(openai_server):
    from praisonai.integrations.managed_local import LocalManagedAgent, LocalManagedConfig

    managed = LocalManagedAgent(config=LocalManagedConfig(tools=["read_file"]))
    managed._ensure_agent().chat("hello")

    _assert_luna_tool_request(openai_server[-1])


def test_flow_default_sends_a_valid_tool_request(openai_server):
    from praisonaiagents import Agent
    from praisonai.flow.converter import YAMLToLangflowConverter

    def lookup(word: str) -> str:
        """Look a word up."""
        return word

    config = {"instructions": "Help.", "llm": f"openai/{MODEL}"}
    node = YAMLToLangflowConverter()._create_agent_node("a", config)
    llm = node["data"]["node"]["template"]["llm"]["value"]
    Agent(instructions="Help.", llm=llm, tools=[lookup]).chat("hello")

    _assert_luna_tool_request(openai_server[-1])


@pytest.mark.parametrize("model", [f"openai/{MODEL}", "openai/gpt-4o-mini", None])
def test_flow_round_trip_keeps_the_named_model_and_adds_none(model):
    from praisonai.flow.converter import LangflowToYAMLConverter, YAMLToLangflowConverter

    config = {"instructions": "Help.", **({"llm": model} if model else {})}
    node = YAMLToLangflowConverter()._create_agent_node("a", config)
    exported = yaml.safe_load(LangflowToYAMLConverter().convert({"data": {"nodes": [node], "edges": []}}))
    assert [agent.get("llm") for agent in exported["agents"].values()] == [model]


@pytest.mark.parametrize("key", ["llm", "default_llm"])
def test_flow_import_gives_agents_the_workflow_model(key):
    from praisonai.flow.converter import YAMLToLangflowConverter

    raw = {"workflow": {key: "gemini/x"}, "agents": {"a": {"role": "r"}, "b": {"llm": "groq/y"}}}
    nodes, _ = YAMLToLangflowConverter()._convert_workflow_to_nodes(None, raw)
    models = [n["data"]["node"]["template"]["llm"]["value"] for n in nodes[:2]]
    assert models == ["gemini/x", "groq/y"]


@pytest.mark.parametrize(
    "configured, sent",
    [
        (None, {"model": MODEL, "reasoning_effort": "none", "max_completion_tokens": 500}),
        ("gpt-4o-mini", {"model": "gpt-4o-mini", "max_tokens": 500}),
        ("openai/gpt-4o-mini", {"model": "gpt-4o-mini", "max_tokens": 500}),
        ("my-local-model", {"model": "my-local-model", "max_tokens": 500}),
    ],
)
def test_lightrag_calls_the_configured_model(monkeypatch, configured, sent):
    from praisonai.persistence.knowledge.lightrag_adapter import LightRAGKnowledgeStore

    calls = []

    async def openai_complete_if_cache(model, prompt, system_prompt=None, history_messages=(), **kwargs):
        calls.append({"model": model, **kwargs})
        return "summary"

    lightrag = ModuleType("lightrag")
    lightrag.LightRAG = lambda **kwargs: SimpleNamespace(**kwargs)
    lightrag.QueryParam = object
    lightrag_llm = ModuleType("lightrag.llm")
    lightrag_llm.openai_complete_if_cache = openai_complete_if_cache
    lightrag_llm.openai_embedding = object()
    monkeypatch.setitem(sys.modules, "lightrag", lightrag)
    monkeypatch.setitem(sys.modules, "lightrag.llm", lightrag_llm)

    for name in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    store = LightRAGKnowledgeStore(**({"llm_model": configured} if configured else {}))
    store._init_client()
    result = asyncio.run(
        store._rag.llm_model_func("Summarise", max_tokens=500, keyword_extraction=True)
    )

    assert result == "summary"
    assert calls == [sent]
