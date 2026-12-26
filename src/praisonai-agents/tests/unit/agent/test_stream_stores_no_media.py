"""A streamed turn stores the text of a tool's image result, not its base64 data, as chat() does."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.tool_execution import MEDIA_DROPPED_NOTE
from praisonaiagents.session.store import DefaultSessionStore

DATA = "iVBORw0KGgoAAAANSUhEUg" * 20
IMAGE = {"type": "image", "data": DATA, "mimeType": "image/png"}


@pytest.fixture
def server(monkeypatch, tmp_path):
    """An OpenAI-compatible server: a call of ``shot``, then an answer."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append(body)
            message, finish = {"role": "assistant", "content": "A picture."}, "stop"
            if len(bodies) == 1:
                message, finish = {"role": "assistant", "content": None, "tool_calls": [
                    {"index": 0, "id": "c1", "type": "function",
                     "function": {"name": "shot", "arguments": "{}"}}]}, "tool_calls"
            base = {"id": "r", "created": 1, "model": body["model"]}
            if body.get("stream"):
                kind, chunks = "text/event-stream", [
                    {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": delta, "finish_reason": end}]}
                    for delta, end in ((message, None), ({}, finish))]
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            else:
                kind, data = "application/json", json.dumps({
                    **base, "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{http.server_address[1]}/v1")
    yield bodies
    http.shutdown()
    http.server_close()


@pytest.mark.parametrize("mode", ["chat", "stream"])
@pytest.mark.parametrize("parts, stored", [
    ([IMAGE], MEDIA_DROPPED_NOTE),
    ([{"type": "text", "text": "The login page"}, IMAGE], "The login page"),
    ({"page": 1}, '{"page": 1}'),
], ids=["image", "image_and_text", "plain"])
def test_the_session_keeps_the_text_of_an_image_result(server, tmp_path, mode, parts, stored):
    def shot():
        """Take a screenshot."""
        return parts

    store = DefaultSessionStore(session_dir=str(tmp_path / "sessions"))
    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", tools=[shot], output="silent",
                  memory={"session_id": "s1"})
    agent._session_store = store
    answer = agent.chat("look") if mode == "chat" else "".join(agent.iter_stream("look"))

    assert answer == "A picture."
    assert (DATA in json.dumps(server[1])) is isinstance(parts, list)  # the model still sees the picture
    messages = store.get_session("s1").messages
    assert [m.role for m in messages] == ["user", "assistant", "tool", "assistant"]
    assert json.loads(messages[2].content) == parts if isinstance(parts, dict) else messages[2].content == stored
    assert messages[2].tool_call_id == "c1"
