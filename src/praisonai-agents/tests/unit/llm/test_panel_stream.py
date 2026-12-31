"""A streamed turn of a panel model asks the reference models, as chat() does."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent

pytest.importorskip("litellm")


class ModelServer:
    """A local OpenAI-compatible server. ``reply(request)`` gives a text or a list of (tool, arguments)."""

    def __init__(self, reply):
        self.requests, outer = [], self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if "messages" not in request:  # the Responses API: the client falls back
                    return self.send_error(404)
                outer.requests.append(request)
                number, answer = len(outer.requests), outer.reply(request)
                message, finish = {"role": "assistant", "content": answer}, "stop"
                if not isinstance(answer, str):
                    message, finish = {"role": "assistant", "content": None, "tool_calls": [
                        {"index": i, "id": f"c{number}_{i}", "type": "function",
                         "function": {"name": name, "arguments": json.dumps(arguments)}}
                        for i, (name, arguments) in enumerate(answer)]}, "tool_calls"
                out = {"id": "x", "created": 0, "model": request["model"],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
                if request.get("stream"):
                    kind, chunk = "text/event-stream", dict(out, object="chat.completion.chunk")
                    chunks = [
                        dict(chunk, choices=[{"index": 0, "delta": message, "finish_reason": None}], usage=None),
                        dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=None),
                        dict(chunk, choices=[])]
                    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                else:
                    kind = "application/json"
                    body = json.dumps(dict(out, object="chat.completion", choices=[
                        {"index": 0, "message": message, "finish_reason": finish}]))
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body.encode())))
                self.end_headers()
                self.wfile.write(body.encode())

        self.reply = reply
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def model_server(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    servers = []

    def start(reply):
        server = ModelServer(reply)
        servers.append(server)
        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
            monkeypatch.setenv(name, server.url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
        return server

    yield start
    for server in servers:
        server.close()


def lookup(q: str) -> str:
    """Look something up."""
    return "found"


def panel_agent(server, **kwargs):
    return Agent(name="p", instructions="hi", output="silent", rules=False, llm={
        "provider": "panel", "references": ["openai/ref-a", "openai/ref-b"], "aggregator": "openai/agg",
        "base_url": server.url, "api_key": "k"}, **kwargs)


RUN = {
    "chat": lambda agent, prompt: agent.chat(prompt),
    "start": lambda agent, prompt: "".join(agent.start(prompt, stream=True)),
    "iter_stream": lambda agent, prompt: "".join(agent.iter_stream(prompt)),
}


@pytest.mark.parametrize("mode", RUN)
def test_references_are_asked_and_their_advice_is_sent(model_server, mode):
    server = model_server(lambda request: "answer" if request["model"] == "agg" else f"advice of {request['model']}")
    agent = panel_agent(server)

    assert RUN[mode](agent, "go") == "answer"

    assert sorted(r["model"] for r in server.requests) == ["agg", "ref-a", "ref-b"]
    sent = server.requests[-1]["messages"][-1]["content"]
    assert sent.startswith("go") and "advice of ref-a" in sent and "advice of ref-b" in sent
    assert "advice of" not in str(agent.chat_history)


@pytest.mark.parametrize("mode", RUN)
def test_references_are_asked_once_in_a_turn_with_a_tool(model_server, mode):
    def reply(request):
        if request["model"] == "agg" and not any(m["role"] == "tool" for m in request["messages"]):
            return [("lookup", {"q": "x"})]
        return "answer"

    server = model_server(reply)

    assert RUN[mode](panel_agent(server, tools=[lookup]), "go") == "answer"

    assert sorted(r["model"] for r in server.requests) == ["agg", "agg", "ref-a", "ref-b"]


def test_a_stream_nobody_reads_asks_nobody(model_server):
    server = model_server(lambda request: "answer")

    stream = panel_agent(server).iter_stream("go")
    assert server.requests == []
    assert "".join(stream) == "answer"
    assert len(server.requests) == 3
