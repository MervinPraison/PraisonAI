"""Commands run on a terminal show an approval prompt that can be answered."""

import json
import os
import re
import select
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pty = pytest.importorskip("pty")

WRITE = ("write_file", {"filepath": "out.txt", "content": "x"})
READ = ("read_file", {"filepath": "notes.txt"})
RULE = 'permissions:\n  "bash:rm *": deny\n'
ASK = 'permissions:\n  default: ask\n  "bash:git *": allow\n'


class _ToolCallingModel(BaseHTTPRequestHandler):
    """Chat endpoint that calls ``server.call`` once, then answers."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        name, arguments = self.server.call
        results = [m["content"] for m in body.get("messages", []) if m.get("role") == "tool"]
        self.server.results += results
        offered = [t["function"]["name"] for t in body.get("tools") or []]
        message, reason = {"role": "assistant", "content": "FINAL TEXT"}, "stop"
        if name in offered and not results:
            call = {"index": 0, "id": "call1", "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments)}}
            message, reason = {"role": "assistant", "content": None, "tool_calls": [call]}, "tool_calls"
        base = {"id": "c1", "created": 1, "model": "m"}
        if body.get("stream"):
            events = [{**base, "object": "chat.completion.chunk", "choices": [choice]} for choice in (
                {"index": 0, "delta": message, "finish_reason": None},
                {"index": 0, "delta": {}, "finish_reason": reason},
            )]
            kind, text = "text/event-stream", "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        else:
            kind, text = "application/json", json.dumps({
                **base, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": reason, "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            })
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(text)))
        self.end_headers()
        self.wfile.write(text.encode())


@pytest.fixture
def terminal(tmp_path):
    """Run a command on a terminal, answer its prompt, and return what it showed and the tool results."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ToolCallingModel)
    server.results = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home, work = tmp_path / "home", tmp_path / "work"
    (home / ".praisonai").mkdir(parents=True)
    work.mkdir()
    (work / "notes.txt").write_text("hello\n")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PRAISON", "OPENAI", "PYTEST")) and "proxy" not in k.lower()}
    env.update(HOME=str(home), OPENAI_API_KEY="sk-test", PRAISONAI_TELEMETRY_DISABLED="true", TERM="xterm",
               COLUMNS="150", OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1")

    def _run(argv, call, rules, answer, limit=50):
        server.call = call
        (home / ".praisonai" / "config.yaml").write_text(rules)
        pid, fd = pty.fork()
        if pid == 0:
            os.chdir(work)
            os.execve(sys.executable, [sys.executable, "-m", "praisonai", *argv], env)
        shown, answered, deadline = "", False, time.monotonic() + limit
        try:
            while time.monotonic() < deadline:
                if select.select([fd], [], [], 0.2)[0]:
                    try:
                        data = os.read(fd, 65536)
                    except OSError:  # the command ended
                        break
                    if not data:
                        break
                    shown += re.sub(r"\x1b\[[0-9;?]*[a-zA-Z]", "", data.decode(errors="replace"))
                elif not answered and re.search(r"(\(n\)|Your choice): ?$", shown):
                    os.write(fd, answer.encode() + b"\n")
                    answered = True
            else:
                pytest.fail(f"still waiting after {limit}s: {shown[-1500:]}")
        finally:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            os.close(fd)
        return shown, " ".join(map(str, server.results))

    yield _run
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("answer, written", [("", False), ("n", False), ("o", True)])
def test_a_run_with_rules_keeps_the_default_prompt(terminal, tmp_path, answer, written):
    shown, _ = terminal(["run", "go"], WRITE, RULE, answer)
    assert "Choice [o/s/a/n/d/v] (n):" in shown and "Your choice" not in shown  # [v]: the diff is not the whole call
    assert (tmp_path / "work/out.txt").exists() is written


@pytest.mark.parametrize("action, written", [("allow", True), ("deny", False)])
def test_a_rule_that_decides_a_run_asks_nothing(terminal, tmp_path, action, written):
    shown, _ = terminal(["run", "go"], WRITE, f'permissions:\n  "write_file:*": {action}\n', "")
    assert "Tool Approval Required" not in shown
    assert (tmp_path / "work/out.txt").exists() is written


@pytest.mark.parametrize("answer, read", [("n", False), ("o", True)])
def test_a_chat_prompt_is_shown(terminal, answer, read):
    shown, results = terminal(["chat", "go"], READ, ASK, answer)
    assert "Choice [o/s/a/n/d] (n):" in shown and "FINAL TEXT" in shown
    assert ("hello" in results) is read and ("User denied" in results) is not read
