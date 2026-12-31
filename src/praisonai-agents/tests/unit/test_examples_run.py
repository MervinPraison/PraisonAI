"""Some of the repo's examples run from start to end against a local stand-in for the model."""

import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "python"
ANSWER = "hello from the local model"

pytestmark = pytest.mark.skipif(not EXAMPLES.is_dir(), reason="examples/ not present (installed package)")


class _Model(BaseHTTPRequestHandler):
    """Answers Chat Completions and Responses, at once or as a stream.

    A request that offers tools gets one call of the first tool, then the text.
    """

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.requests.append(body)
        responses = self.path.endswith("/responses")
        turns = body.get("input" if responses else "messages")
        turns = turns if isinstance(turns, list) else []
        answered = any(t.get("role") == "tool" or t.get("type") == "function_call_output" for t in turns)
        tools = [t.get("function", t).get("name") for t in body.get("tools") or ()]
        call = tools[0] if tools and not answered else None
        events = (self._responses if responses else self._chat)(body, call)
        if body.get("stream"):
            data = "".join(f"data: {json.dumps(event)}\n\n" for event in events[:-1])
            self._send("text/event-stream", data + ("" if responses else "data: [DONE]\n\n"))
        else:
            self._send("application/json", json.dumps(events[-1]))

    def _send(self, kind, text):
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(text.encode())))
        self.end_headers()
        self.wfile.write(text.encode())

    @staticmethod
    def _arguments(body, name):
        """One plausible value for each argument the tool requires."""
        tool = next(t.get("function", t) for t in body["tools"] if t.get("function", t).get("name") == name)
        values = {"string": "x", "integer": 1, "number": 1.0, "boolean": True, "array": [], "object": {}}
        schema = tool.get("parameters") or {}
        properties = schema.get("properties", {})
        return json.dumps({key: values.get(properties[key].get("type"), "x") for key in schema.get("required", ())})

    def _chat(self, body, call):
        """The stream's chunks, then the whole reply."""
        base = {"id": "c", "created": 1, "model": body["model"]}
        message = {"role": "assistant", "content": None if call else ANSWER}
        if call:
            message["tool_calls"] = [{"index": 0, "id": "call_1", "type": "function",
                                      "function": {"name": call, "arguments": self._arguments(body, call)}}]
        finish = "tool_calls" if call else "stop"
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        chunk = {**base, "object": "chat.completion.chunk"}
        return [
            {**chunk, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
            {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage},
            {**base, "object": "chat.completion", "usage": usage,
             "choices": [{"index": 0, "message": message, "finish_reason": finish}]},
        ]

    def _responses(self, body, call):
        if call:
            item = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": call,
                    "arguments": self._arguments(body, call), "status": "completed"}
        else:
            item = {"type": "message", "id": "m_1", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": ANSWER, "annotations": []}]}
        whole = {"id": "r", "object": "response", "created_at": 1, "status": "completed", "model": body["model"],
                 "output": [item], "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                 "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2,
                           "input_tokens_details": {"cached_tokens": 0},
                           "output_tokens_details": {"reasoning_tokens": 0}}}
        text = [] if call else [{"type": "response.output_text.delta", "item_id": "m_1", "output_index": 0,
                                 "content_index": 0, "sequence_number": 1, "delta": ANSWER}]
        return [*text, {"type": "response.output_item.done", "output_index": 0, "sequence_number": 2, "item": item},
                {"type": "response.completed", "sequence_number": 3, "response": whole}, whole]


@pytest.fixture
def model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("name", [
    "lite_agent_example.py",
    "dict_config_example.py",
    "handoff/handoff_basic.py",
    "general/orchestrator-workers.py",
    "workflows/simple_workflow.py",
    "workflows/workflow_parallel.py",
])
def test_example_runs(model, name, tmp_path):
    # Only what Python needs to start: no key, proxy or model setting of the developer
    # reaches the example, which runs outside the network guard of conftest.py.
    keep = ("PATH", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "VIRTUAL_ENV")
    env = {
        **{key: os.environ[key] for key in keep if key in os.environ},
        "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "PRAISONAI_HOME": str(tmp_path / "home"),
        "OPENAI_API_KEY": "sk-not-a-real-key",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{model.server_port}/v1",
        "OPENAI_API_BASE": f"http://127.0.0.1:{model.server_port}/v1",
        "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH", "")]),
        "PRAISONAI_TELEMETRY_DISABLED": "true", "LITELLM_LOCAL_MODEL_COST_MAP": "True", "PYTHONIOENCODING": "utf-8", "COLUMNS": "200",
    }
    done = subprocess.run([sys.executable, str(EXAMPLES / name)], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL,
                          capture_output=True, text=True, encoding="utf-8", timeout=100)
    output = done.stdout + done.stderr
    assert done.returncode == 0, output[-3000:]
    assert model.requests, "the example sent no request to the model"
    # An example can print an error and still end with exit code 0.
    assert ANSWER in re.sub(r"\s+", " ", output), output[-3000:]
    assert "Traceback" not in output, output[-3000:]
