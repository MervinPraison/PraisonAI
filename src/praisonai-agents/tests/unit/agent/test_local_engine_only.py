"""``model="local:ollama"``: name only the engine, and the resolver picks a model."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.local import (
    HttpReply, InvalidLocalSpecError, LocalEngine, NoLocalEngineError, parse_spec, resolve,
)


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
def no_local_settings(monkeypatch, tmp_path):
    from praisonaiagents.config.loader import clear_config_cache

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in ("PRAISONAI_LOCAL_BASE_URL", "PRAISONAI_LOCAL_ENGINE", "PRAISONAI_LOCAL_MODEL",
                 "OLLAMA_HOST", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    clear_config_cache()
    yield
    clear_config_cache()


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


@pytest.fixture
def shared_port_transport(monkeypatch):
    monkeypatch.setenv("PRAISONAI_LOCAL_TTL", "0")
    monkeypatch.setenv("PRAISONAI_LOCAL_NEG_TTL", "0")

    def make_transport(versions, health_status=404):
        responses = {
            "http://127.0.0.1:8000/version": versions,
            "http://127.0.0.1:8000/health": HttpReply(health_status),
            "http://127.0.0.1:8000/v1/models": HttpReply(200, b'{"data": [{"id": "tiny"}]}'),
        }
        return lambda method, url, body, timeout: responses.get(url, HttpReply(404))

    return make_transport



@pytest.mark.parametrize("spec", ["vllm", "vllm/tiny"])
def test_named_non_ollama_engine_ignores_ollama_host(spec, shared_port_transport, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11434")
    responses = shared_port_transport(HttpReply(200, b'{"version": "0.12.0"}'))
    requested_urls = []

    def transport(method, url, body, timeout):
        requested_urls.append(url)
        return responses(method, url, body, timeout)

    target = resolve(spec, refresh=True, transport=transport)

    assert target.engine == LocalEngine.VLLM
    assert target.model_id == "tiny"
    assert requested_urls
    assert all(url.startswith("http://127.0.0.1:8000/") for url in requested_urls)


def test_automatic_discovery_rejects_a_different_engine_on_the_same_port(shared_port_transport):
    transport = shared_port_transport(HttpReply(200, b'{"version": "0.12.0"}'), health_status=200)

    assert resolve("vllm", refresh=True, transport=transport).engine == LocalEngine.VLLM
    with pytest.raises(NoLocalEngineError, match="'transformers_serve'.*'vllm'.*8000"):
        resolve("transformers_serve", refresh=True, transport=transport)


@pytest.mark.parametrize("health_status", [200, 404])
def test_automatic_discovery_preserves_unidentified_server_fallback(shared_port_transport, health_status):
    transport = shared_port_transport(HttpReply(404), health_status=health_status)

    target = resolve("transformers_serve", refresh=True, transport=transport)

    assert target.engine == LocalEngine.UNKNOWN
    assert target.model_id == "tiny"


@pytest.mark.parametrize("name", ["llamafile", "localai", "ramalama", "unknown"])
def test_an_engine_that_is_not_searched_asks_for_its_address(name):
    with pytest.raises(NoLocalEngineError, match=f"'{name}'.*PRAISONAI_LOCAL_BASE_URL"):
        Agent(name="a", instructions="hi", model=f"local:{name}")


def test_an_engine_that_is_not_searched_works_with_its_address(ollama, monkeypatch):
    monkeypatch.setenv("PRAISONAI_LOCAL_BASE_URL", ollama)
    agent = Agent(name="a", instructions="hi", model="local:llamafile/tiny")
    assert (agent.llm_instance.model, agent.llm_instance.base_url) == ("openai/tiny", f"{ollama}/v1")
