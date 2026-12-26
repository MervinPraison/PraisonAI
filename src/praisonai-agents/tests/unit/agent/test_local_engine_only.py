"""``model="local:ollama"``: name only the engine, and the resolver picks a model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.local import InvalidLocalSpecError, LocalEngine, NoLocalEngineError, parse_spec


class _Ollama(BaseHTTPRequestHandler):
    def _answer(self):
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        body = {"/": "Ollama is running",
                "/api/version": {"version": "0.12.0"},
                "/api/tags": {"models": [{"name": "qwen3:0.6b", "model": "qwen3:0.6b"}]},
                "/api/show": {"capabilities": ["completion", "tools"]},
                "/v1/models": {"data": [{"id": "tiny"}]}}.get(self.path)
        self.send_response(200 if body else 404)
        self.end_headers()
        self.wfile.write((body if isinstance(body, str) else json.dumps(body or {})).encode())

    do_GET = do_POST = _answer

    def log_message(self, *args):
        pass


@pytest.fixture(autouse=True)
def no_local_settings(monkeypatch):
    for name in ("PRAISONAI_LOCAL_BASE_URL", "PRAISONAI_LOCAL_ENGINE", "PRAISONAI_LOCAL_MODEL",
                 "OLLAMA_HOST", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def ollama(monkeypatch):
    server = HTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{server.server_port}")
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_agent_takes_an_engine_without_a_model(ollama):
    agent = Agent(name="a", instructions="hi", model="local:ollama")
    assert agent.llm_instance.model == "ollama/qwen3:0.6b"
    assert agent.llm_instance.base_url == ollama


@pytest.mark.parametrize("name", ["ollama", "llama_cpp", "lm_studio", "vLLM"])
def test_an_engine_name_is_a_spec(name):
    assert parse_spec(name) == (LocalEngine(name.lower()), None, None)


@pytest.mark.parametrize("spec", ["olama", "qwen3:0.6b", "nobody/llama3"])
def test_an_unknown_engine_is_still_refused(spec):
    with pytest.raises(InvalidLocalSpecError, match="'<engine>/<model>'"):
        parse_spec(spec)


@pytest.mark.parametrize("name", ["llamafile", "localai", "ramalama", "unknown"])
def test_an_engine_that_is_not_searched_asks_for_its_address(name):
    with pytest.raises(NoLocalEngineError, match=f"'{name}'.*PRAISONAI_LOCAL_BASE_URL"):
        Agent(name="a", instructions="hi", model=f"local:{name}")


def test_an_engine_that_is_not_searched_works_with_its_address(ollama, monkeypatch):
    monkeypatch.setenv("PRAISONAI_LOCAL_BASE_URL", ollama)
    agent = Agent(name="a", instructions="hi", model="local:llamafile/tiny")
    assert (agent.llm_instance.model, agent.llm_instance.base_url) == ("openai/tiny", f"{ollama}/v1")
