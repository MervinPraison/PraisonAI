"""copy.deepcopy(agent) must work after the agent has answered, not only before."""
import asyncio
import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent


class _Model(BaseHTTPRequestHandler):
    status = 200

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["content-length"])))
        base = {"id": "x", "created": 1, "model": request["model"]}
        message = {"role": "assistant", "content": "ok"}
        kind = "application/json"
        if self.status != 200:
            body = b'{"error": {"message": "refused", "type": "invalid_request_error"}}'
        elif request.get("stream"):
            kind = "text/event-stream"
            chunks = [{"index": 0, "delta": message, "finish_reason": None},
                      {"index": 0, "delta": {}, "finish_reason": "stop"}]
            body = b"".join(b"data: " + json.dumps(
                {**base, "object": "chat.completion.chunk", "choices": [c]}).encode() + b"\n\n" for c in chunks)
        else:
            body = json.dumps({**base, "object": "chat.completion", "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}]}).encode()
        self.send_response(self.status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def make_agent(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setattr(_Model, "status", 200)
    models = {"openai": "gpt-4o-mini",
              "litellm": {"model": "openai/local-model", "base_url": url, "api_key": "test"}}
    yield lambda route: Agent(name="a", instructions="x", model=models[route], output="silent")
    server.shutdown()
    server.server_close()


WAYS = {
    "chat": lambda agent, text: agent.chat(text),
    "achat": lambda agent, text: asyncio.run(agent.achat(text)),
    "stream": lambda agent, text: "".join(agent.iter_stream(text)),
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("route", ["openai", "litellm"])
def test_copy_after_a_turn_answers_and_keeps_its_own_history(make_agent, route, way):
    agent = make_agent(route)
    assert WAYS[way](agent, "first") == "ok"
    clone = copy.deepcopy(agent)
    assert WAYS[way](clone, "to the copy") == "ok"
    assert WAYS[way](agent, "to the original") == "ok"
    asked = [[m["content"] for m in a.chat_history if m["role"] == "user"] for a in (agent, clone)]
    assert asked == [["first", "to the original"], ["first", "to the copy"]]


def test_late_tool_result_goes_to_the_copy(make_agent):
    agent = make_agent("litellm")
    agent.chat("first")
    clone = copy.deepcopy(agent)
    for who in (agent, clone):
        who.chat_history.append({"role": "tool", "tool_call_id": "c1", "content": "pending"})
    clone._llm_instance._agent_history_append(
        {"role": "tool", "tool_call_id": "c1", "content": "late"}, "pending")
    assert clone.chat_history[-1]["content"] == "late"
    assert agent.chat_history[-1]["content"] == "pending"


@pytest.mark.parametrize("route", ["openai", "litellm"])
def test_copy_after_a_failed_turn(make_agent, monkeypatch, route):
    agent = make_agent(route)
    monkeypatch.setattr(_Model, "status", 400)
    with pytest.warns(FutureWarning):
        assert agent.chat("first") is None
    assert agent._last_error is not None
    clone = copy.deepcopy(agent)
    assert clone._last_error is agent._last_error
    monkeypatch.setattr(_Model, "status", 200)
    assert clone.chat("again") == "ok"


def test_copy_made_by_a_tool_starts_outside_the_running_turn(make_agent):
    agent = make_agent("openai")
    agent._active_turn_token = object()
    agent._turns_in_flight = 1
    clone = copy.deepcopy(agent)
    assert getattr(clone, "_active_turn_token", None) is None
    assert getattr(clone, "_turns_in_flight", 0) == 0


def test_copy_of_a_used_router_agent(make_agent):
    from praisonaiagents.agent.router_agent import RouterAgent

    make_agent("openai")  # points the environment to the local server
    router = RouterAgent(name="r", instructions="x", models=["gpt-4o-mini"], output="silent")
    assert router.chat("first") == "ok"
    assert copy.deepcopy(router).chat("again") == "ok"


def test_copy_made_during_a_skill_review_can_review_later(make_agent):
    agent = make_agent("openai")
    agent._in_skill_review = True
    assert copy.deepcopy(agent)._in_skill_review is False
    assert agent._in_skill_review is True
