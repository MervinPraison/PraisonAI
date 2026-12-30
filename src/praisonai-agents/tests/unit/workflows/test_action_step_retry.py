"""A step that has an action but no agent keeps one agent for all its attempts."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import AgentFlow, Task, tool
from praisonaiagents.tools import registry
from praisonaiagents.workflows import parallel


@pytest.fixture
def paying_model(monkeypatch, tmp_path):
    """A local model that pays the invoice unless its messages show that it has."""

    monkeypatch.setattr(registry, "_global_registry", registry.ToolRegistry(discovery_enabled=False))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            if any(message["role"] == "tool" for message in request["messages"]):
                message, finish = {"role": "assistant", "content": "Paid."}, "stop"
            else:
                call = {"index": 0, "id": "call-1", "type": "function",
                        "function": {"name": "charge", "arguments": '{"invoice": "A-17"}'}}
                message = {"role": "assistant", "content": None, "tool_calls": [call]}
                finish = "tool_calls"
            stream = bool(request.get("stream"))
            choice = {"index": 0, "delta" if stream else "message": message, "finish_reason": finish}
            body = json.dumps({
                "id": "1", "created": 1, "model": request["model"], "choices": [choice],
                "object": "chat.completion.chunk" if stream else "chat.completion",
            }).encode()
            if stream:
                body = b"data: " + body + b"\n\ndata: [DONE]\n\n"
            self.send_response(200)
            self.send_header("content-type", "text/event-stream" if stream else "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{httpd.server_address[1]}/v1")
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield
    httpd.shutdown()
    httpd.server_close()


@pytest.mark.parametrize("mode", ["start", "astart"])
@pytest.mark.parametrize("nested", [False, True], ids=["top-level", "nested"])
def test_a_rejected_answer_does_not_repeat_the_tools_of_an_action_step(paying_model, nested, mode):
    charged, checked = [], []

    @tool
    def charge(invoice: str) -> str:
        """Charge an invoice."""
        charged.append(invoice)
        return "charged"

    def reject_once(result):
        checked.append(result.output)
        return (True, result.output) if len(checked) > 1 else (False, "Add the date.")

    step = Task(name="pay", action="Pay invoice A-17.", tools=[charge], guardrails=reject_once)
    flow = AgentFlow(steps=[parallel([step])] if nested else [step], output="silent")
    if mode == "start":
        result = flow.start("go", llm="gpt-4o-mini")
    else:
        result = asyncio.run(flow.astart("go", llm="gpt-4o-mini"))

    assert result["output"] == "Paid."
    assert len(checked) == 2
    assert charged == ["A-17"]
