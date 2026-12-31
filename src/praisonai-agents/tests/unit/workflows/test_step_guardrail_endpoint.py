"""A text guardrail asks the model, endpoint and key of the agent it checks."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, AgentFlow, Task


@pytest.fixture
def server(monkeypatch, tmp_path):
    """An OpenAI-compatible server; yields its URL and the ``(model, key, judging)`` it saw."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            judging = "quality assurance validator" in str(request["messages"])
            seen.append((request["model"], self.headers["authorization"], judging))
            body = json.dumps({
                "id": "1", "object": "chat.completion", "created": 1, "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": "PASS" if judging else "hello"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield url, seen
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("mode", ["start", "astart"])
@pytest.mark.parametrize("model", ["llama3.1", "claude-compatible", "gpt-4o-mini"])
def test_step_guardrail_uses_the_server_from_the_environment(server, model, mode, capsys):
    _url, seen = server
    agent = Agent(instructions="hi", model=model, api_key="agent-key", output="silent")
    flow = AgentFlow(output="silent", steps=[
        Task(name="s", agent=agent, action="go", guardrails="be polite", max_retries=1)])
    capsys.readouterr()
    result = flow.start("go") if mode == "start" else asyncio.run(flow.astart("go"))
    assert (result["status"], result["output"]) == ("completed", "hello")
    assert seen == [(model, "Bearer agent-key", False), (model, "Bearer agent-key", True)]
    assert "validator" not in capsys.readouterr().out


def test_agent_guardrail_follows_the_default_model_of_its_flow(server):
    _url, seen = server
    agent = Agent(instructions="hi", guardrails="be polite", output="silent")
    result = AgentFlow(steps=[agent], llm="llama3.1", output="silent").start("go")
    assert result["status"] == "completed"
    assert [(model, judging) for model, _key, judging in seen] == [("llama3.1", False), ("llama3.1", True)]
