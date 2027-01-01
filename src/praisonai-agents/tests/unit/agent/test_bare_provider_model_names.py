"""A bare Claude or Gemini model name goes to its own provider, not to OpenAI."""
import asyncio
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import LLMConfig
from praisonaiagents.llm.model_providers import own_provider_model_name

BARE = [("claude-sonnet-4-5", "anthropic/claude-sonnet-4-5"), ("gemini-3.8-flash", "gemini/gemini-3.8-flash")]


@pytest.fixture(autouse=True)
def _openai_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_MODEL_NAME", "PRAISONAI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test")


@pytest.mark.parametrize("bare, full", BARE)
def test_bare_name_selects_its_own_provider(bare, full):
    agent = Agent(instructions="x", model=bare, api_key="k")
    assert (agent.llm, agent._using_custom_llm) == (full, True)
    assert agent._llm_init_params["model"] == full
    assert agent._llm_init_params["api_key"] == "k"


@pytest.mark.parametrize("name", [
    "gpt-6-luna", "anthropic/claude-sonnet-4-5", "openrouter/anthropic/claude-sonnet-4-5",
    "us.anthropic.claude-sonnet-4-5-v1:0", "claude-sonnet-4-5@20250929", "my-claude-proxy", None])
def test_other_names_stay_as_they_are(name):
    assert own_provider_model_name(name) == name


@pytest.mark.parametrize("variable", ["OPENAI_BASE_URL", "OPENAI_API_BASE"])
def test_a_server_from_the_environment_gets_the_bare_name(monkeypatch, variable):
    monkeypatch.setenv(variable, "http://127.0.0.1:9/v1")
    agent = Agent(instructions="x", model="claude-sonnet-4-5")
    assert (agent.llm, agent._using_custom_llm) == ("claude-sonnet-4-5", False)


def test_base_url_gets_the_bare_names():
    agent = Agent(instructions="x", base_url="http://127.0.0.1:9/v1", api_key="k",
                  model=LLMConfig(model="claude-sonnet-4-5", fallback_models=["claude-haiku-4-5"]))
    assert (agent.llm, agent.fallback_models) == ("claude-sonnet-4-5", ["claude-haiku-4-5"])


def test_openai_url_in_the_environment_is_not_another_server(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    assert Agent(instructions="x", model="claude-sonnet-4-5").llm == "anthropic/claude-sonnet-4-5"


def test_model_from_the_environment(monkeypatch):
    monkeypatch.setattr(Agent, "_get_default_model", classmethod(lambda cls: "claude-sonnet-4-5"))
    agent = Agent(instructions="x")
    assert (agent.llm, agent._using_custom_llm) == ("anthropic/claude-sonnet-4-5", True)


def test_team_default_switch_and_fallback_models():
    agent = Agent(instructions="x")
    agent._apply_default_llm("claude-sonnet-4-5")  # AgentTeam(llm=...) and AgentFlow(llm=...)
    assert (agent.llm, agent._using_custom_llm) == ("anthropic/claude-sonnet-4-5", True)
    agent.switch_model("gemini-3.8-flash")
    assert (agent.llm, agent.llm_instance.model) == ("gemini/gemini-3.8-flash",) * 2
    agent = Agent(instructions="x", api_key="k",
                  model=LLMConfig(model="claude-sonnet-4-5", fallback_models=["claude-haiku-4-5"]))
    assert agent.fallback_models == ["anthropic/claude-haiku-4-5"]
    # Same provider as the primary, so the fallback keeps the caller's key.
    assert agent._fallback_llm_for(agent.fallback_models[0]).api_key == "k"


def test_clone_keeps_the_provider():
    agent = Agent(instructions="x", model="claude-sonnet-4-5", api_key="k")
    assert agent.clone_for_channel().llm == "anthropic/claude-sonnet-4-5"


def test_the_choice_does_not_import_litellm():
    code = ("import sys; from praisonaiagents import Agent; Agent(instructions='x', model='claude-sonnet-4-5'); "
            "assert 'litellm' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


@pytest.mark.parametrize("way", ["chat", "achat"])
def test_the_request_reaches_the_claude_api(monkeypatch, way):
    pytest.importorskip("litellm")
    seen = []

    class Claude(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append((self.path, body["model"], self.headers["x-api-key"]))
            data = json.dumps({
                "id": "m", "type": "message", "role": "assistant", "model": body["model"],
                "content": [{"type": "text", "text": "hello from Claude"}], "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Claude)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        agent = Agent(instructions="x", model="claude-sonnet-4-5", api_key="claude-key", output="silent")
        answer = agent.chat("hi") if way == "chat" else asyncio.run(agent.achat("hi"))
    finally:
        server.shutdown()
        server.server_close()
    assert answer == "hello from Claude"
    assert seen == [("/v1/messages", "claude-sonnet-4-5", "claude-key")]


def test_an_endpoint_inside_the_model_settings_gets_the_bare_names():
    agent = Agent(instructions="x", llm={"model": "gpt-4o-mini", "base_url": "http://127.0.0.1:9/v1"},
                  fallback_models=["claude-haiku-4-5"], api_key="k")
    assert agent.fallback_models == ["claude-haiku-4-5"]
    agent.switch_model("claude-sonnet-4-5")
    assert agent.llm == "claude-sonnet-4-5"


def test_base_url_gets_the_environment_model_bare_without_litellm(monkeypatch):
    from praisonaiagents.config import agent_init

    monkeypatch.setattr(agent_init, "_plain_endpoint_without_litellm", lambda *args: True)
    monkeypatch.setattr(Agent, "_get_default_model", classmethod(lambda cls: "claude-sonnet-4-5"))
    agent = Agent(instructions="x", base_url="http://127.0.0.1:9/v1", api_key="k")
    assert (agent.llm, agent._using_custom_llm) == ("claude-sonnet-4-5", False)


@pytest.mark.parametrize("bare, full", BARE)
def test_model_settings_without_an_endpoint_get_the_provider(bare, full):
    agent = Agent(instructions="x", llm={"model": bare, "temperature": 0.2}, api_key="k")
    assert agent.llm == full


def test_model_settings_with_their_own_endpoint_keep_the_name():
    agent = Agent(instructions="x", llm={"model": "claude-sonnet-4-5", "base_url": "http://127.0.0.1:9/v1"},
                  api_key="k")
    assert agent.llm == "claude-sonnet-4-5"


@pytest.mark.parametrize("key, value", [("api_base", "http://127.0.0.1:9/v1"), ("provider", "openai"),
                                        ("custom_llm_provider", "vertex_ai")])
def test_settings_with_their_own_route_keep_fallback_and_switch_names(key, value):
    agent = Agent(instructions="x", llm={"model": "gpt-4o-mini", key: value},
                  fallback_models=["claude-haiku-4-5"], api_key="k")
    assert agent.fallback_models == ["claude-haiku-4-5"]
    agent.switch_model("claude-sonnet-4-5")
    assert agent.llm == "claude-sonnet-4-5"


def test_qualify_model_for_route_helper():
    from praisonaiagents.llm.model_providers import qualify_model_for_route

    assert qualify_model_for_route("claude-sonnet-4-5") == "anthropic/claude-sonnet-4-5"
    assert qualify_model_for_route("gemini-3.8-flash") == "gemini/gemini-3.8-flash"
    assert qualify_model_for_route("claude-sonnet-4-5", base_url="http://127.0.0.1:9/v1") == "claude-sonnet-4-5"
    assert qualify_model_for_route("claude-sonnet-4-5", auth="anthropic-oauth") == "claude-sonnet-4-5"
    assert qualify_model_for_route("claude-sonnet-4-5", settings={"provider": "openai"}) == "claude-sonnet-4-5"
    assert qualify_model_for_route("claude-sonnet-4-5", settings={"temperature": 0.2}) == "anthropic/claude-sonnet-4-5"
    assert qualify_model_for_route("gemma-2-9b") == "gemma-2-9b"
    assert qualify_model_for_route(None) is None


def test_own_provider_model_name_delegates_to_resolve_provider(monkeypatch):
    from praisonaiagents.llm import model_providers

    assert not hasattr(model_providers, "_OWN_PROVIDER_PREFIXES")
    monkeypatch.setattr(model_providers, "resolve_provider", lambda m: "custom_gateway")
    assert model_providers.own_provider_model_name("claude-sonnet-4-5") == "claude-sonnet-4-5"
