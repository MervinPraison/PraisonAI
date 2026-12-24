"""An empty but finished Gemini stream is an answer, not a server that sent no stream."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent

pytest.importorskip("litellm")

USAGE = {"promptTokenCount": 7, "candidatesTokenCount": 0, "totalTokenCount": 7}


@pytest.fixture
def server(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.server.requests += 1
            body = f"data: {json.dumps(self.server.reply)}\n\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.requests = 0
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("finish", ["STOP", "MAX_TOKENS"])
@pytest.mark.parametrize("mode", ["iter_stream", "achat"])
def test_an_empty_finished_reply_is_not_a_failure(server, finish, mode):
    candidate = {"index": 0, "content": {"role": "model"}, "finishReason": finish}
    server.reply = {"candidates": [candidate], "usageMetadata": USAGE}
    agent = Agent(instructions="test", output="silent", llm="gemini/gemini-2.5-flash",
                  base_url=f"http://127.0.0.1:{server.server_port}", api_key="test")

    if mode == "iter_stream":
        assert "".join(agent.iter_stream("go")) == ""
    else:
        assert asyncio.run(agent.achat("go", stream=True)) == ""
    assert server.requests == 1  # not asked for again
