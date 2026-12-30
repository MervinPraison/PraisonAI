"""``config={"model", "provider", "temperature"}`` changes one turn, and only that turn."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, ExecutionConfig


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A local OpenAI-style server. ``requests`` holds ``(path, key, body)``, ``answers`` tool calls to give first."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            httpd.requests.append((self.path, self.headers.get("Authorization"), body))
            message = httpd.answers.pop(0) if httpd.answers else {"content": f"from {body['model']}"}
            finish = "tool_calls" if "tool_calls" in message else "stop"
            reply = {"id": "1", "created": 1, "model": body["model"],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            if body.get("stream"):
                chunk = {**reply, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"role": "assistant", **message}, "finish_reason": finish}]}
                kind, data = "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            else:
                kind, data = "application/json", json.dumps({**reply, "object": "chat.completion", "choices": [
                    {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": finish}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests, httpd.answers = [], []
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, f"{httpd.url}/env/v1")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("DEEPSEEK_API_BASE", f"{httpd.url}/deepseek")
    monkeypatch.setattr("praisonaiagents.llm.openai_client._global_client", None, raising=False)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _agent(route, server, **kwargs):
    """An agent on the OpenAI client, or on LiteLLM (a model name that keeps it on Chat Completions)."""
    if route == "native":
        return Agent(name="a", instructions="Help.", llm="small", **kwargs)
    return Agent(name="a", instructions="Help.", llm="openai/small",
                 base_url=f"{server.url}/own/v1", api_key="own-key", **kwargs)


CALLS = {
    "chat": lambda agent, *a, **k: agent.chat(*a, **k),
    "achat": lambda agent, *a, **k: asyncio.run(agent.achat(*a, **k)),
    "start": lambda agent, *a, **k: agent.start(*a, stream=False, **k),
    "astart": lambda agent, *a, **k: asyncio.run(agent.astart(*a, **k)),
    "run": lambda agent, *a, **k: agent.run(*a, **k),
    "stream": lambda agent, *a, **k: "".join(agent.start(*a, stream=True, **k)),
    "iter_stream": lambda agent, *a, **k: "".join(agent.iter_stream(*a, **k)),
}


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("call", CALLS)
def test_config_changes_one_turn(server, route, call):
    agent = _agent(route, server)
    assert CALLS[call](agent, "one", config={"model": "big", "temperature": 0.3}) == "from big"
    assert CALLS[call](agent, "two") == "from small"

    (path, key, first), (_, _, second) = server.requests
    assert (first["model"], first["temperature"]) == ("big", 0.3)
    assert second["model"] == "small" and second.get("temperature") != 0.3
    # The other model of the same provider keeps the address and the key of the agent.
    assert (path, key) == (("/env/v1/chat/completions", "Bearer env-key") if route == "native"
                           else ("/own/v1/chat/completions", "Bearer own-key"))
    assert [m["content"] for m in second["messages"] if m["role"] != "system"] == ["one", "from big", "two"]


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("call", ["chat", "achat", "stream"])
@pytest.mark.parametrize("config", [
    {"model": "deepseek/deepseek-chat"}, {"model": "deepseek-chat", "provider": "deepseek"}])
def test_other_provider_gets_its_own_address_and_key(server, route, call, config):
    agent = _agent(route, server)
    assert CALLS[call](agent, "one", config=config) == "from deepseek-chat"
    path, key, _ = server.requests[0]
    assert path.startswith("/deepseek") and key == "Bearer deepseek-key"
    assert CALLS[call](agent, "two") == "from small"


def test_provider_openai_keeps_the_client_of_an_openai_agent(server):
    agent = Agent(name="a", instructions="Help.", llm="gpt-4o-mini")
    assert agent.chat("one", config={"provider": "openai", "model": "gpt-4o"}) == "from gpt-4o"
    assert server.requests[0][:2] == ("/env/v1/chat/completions", "Bearer env-key")


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("call", ["chat", "achat", "stream"])
def test_every_request_of_a_tool_turn_uses_the_model(server, route, call):
    seen = []

    def look(q: str) -> str:
        """Look it up."""
        seen.append(agent.llm.split("/")[-1])
        agent.switch_model("openai/next")
        return "42"

    agent = _agent(route, server, tools=[look])
    server.answers.append({"content": None, "tool_calls": [
        {"index": 0, "id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"q": "x"}'}}]})
    assert CALLS[call](agent, "one", config={"model": "big"}) == "from big"
    assert [body["model"] for _, _, body in server.requests] == ["big", "big"] and seen == ["big"]
    # switch_model() inside the turn is for the turns after it.
    assert CALLS[call](agent, "two") == "from next"


def test_a_paused_stream_does_not_change_the_agent(server):
    agent = _agent("native", server)
    stream = agent.start("one", stream=True, config={"model": "big"})
    assert next(stream) == "from big"
    assert agent.llm == "small"
    assert asyncio.run(agent.achat("two")) == "from small"  # overlaps with the open stream
    stream.close()
    assert agent.llm == "small"


def test_temperature_argument_wins_and_unknown_keys_are_named(server, caplog):
    agent = _agent("native", server)
    agent.chat("one", temperature=0.1, config={"temperature": 0.9, "top_k": 3})
    assert server.requests[0][2]["temperature"] == 0.1
    assert "ignored: top_k" in caplog.text
    with pytest.raises(TypeError, match="config"):
        agent.chat("two", config={"model": 4})


def test_router_agent_uses_the_named_model(server):
    from praisonaiagents.agent.router_agent import RouterAgent

    agent = RouterAgent(name="r", instructions="Help.", models=["gpt-4o-mini", "gpt-4o"])
    assert agent.chat("one", config={"model": "gpt-4-custom"}) == "from gpt-4-custom"
    usage = agent.get_usage_report()["model_usage"]
    assert usage["gpt-4-custom"]["calls"] == 1 and usage["gpt-4o-mini"]["calls"] == usage["gpt-4o"]["calls"] == 0


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_the_stop_reason_is_that_of_the_last_turn(server, route):
    def look(q: str) -> str:
        """Look it up."""
        return "42"

    call = {"content": None, "tool_calls": [
        {"index": 0, "id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"q": "x"}'}}]}
    agent = _agent(route, server, tools=[look], execution=ExecutionConfig(max_steps=1))
    reasons = []
    for config, answers in ({"model": "big"}, [call, call]), (None, []), (None, [call, call]), ({"model": "big"}, []):
        server.answers[:] = answers
        agent.chat("go", config=config)
        reasons.append(agent.last_stop_reason)
    assert reasons == ["max_steps", "completed", "max_steps", "completed"]


@pytest.mark.parametrize("own, config, sent", [
    ("openai/gpt-4o", {"provider": "azure"}, "azure/gpt-4o"),
    ("gemini/gemini-2.5-flash", {"model": "gemini-2.5-pro"}, "gemini/gemini-2.5-pro"),
    ("small", {"provider": "openai", "model": "big"}, "big"),
    ("small", {"provider": "openrouter", "model": "openai/big"}, "openrouter/openai/big"),
])
def test_the_name_that_a_config_gives(server, own, config, sent):
    from praisonaiagents.agent.turn_model import _read_config

    agent = Agent(name="a", instructions="Help.", llm=own, base_url=f"{server.url}/own/v1", api_key="own-key")
    state = agent._build_turn_model_state(_read_config(agent, config, None)[0])
    assert state["model"] == sent
    keeps_server = "azure" not in sent and "openrouter" not in sent
    assert (state["llm_instance"].base_url == f"{server.url}/own/v1") is keeps_server


def test_the_key_of_one_provider_does_not_go_to_another(server):
    agent = Agent(name="a", instructions="Help.", llm={"model": "claude-sonnet-5-5", "api_key": "own-key"})
    assert agent._build_turn_model_state("gemini-2.5-pro")["llm_instance"].api_key != "own-key"
    assert agent._build_turn_model_state("claude-haiku-5-5")["llm_instance"].api_key == "own-key"


def test_a_stream_without_a_temperature_keeps_the_usual_one(server):
    agent = _agent("native", server)
    "".join(agent.start("one", stream=True))
    "".join(agent.start("two", stream=True, config={"model": "big"}))
    first, second = (body.get("temperature") for _, _, body in server.requests)
    assert first == second


def test_a_refused_first_turn_with_a_config_returns(server):
    agent = _agent("litellm", server)
    agent.__dict__.pop("_last_stop_reason", None)
    with agent._turn_model("openai/big"):
        pass


@pytest.mark.parametrize("call", ["chat", "achat", "stream"])
def test_router_agent_does_not_route_a_turn_with_a_named_model(server, monkeypatch, call):
    from praisonaiagents.agent.router_agent import RouterAgent

    agent = RouterAgent(name="r", instructions="Help.", models=["gpt-4o-mini", "gpt-4o"])
    monkeypatch.setattr(agent, "_route", lambda *_: pytest.fail("routed"))
    assert CALLS[call](agent, "one", config={"model": "gpt-4-custom"}) == "from gpt-4-custom"
