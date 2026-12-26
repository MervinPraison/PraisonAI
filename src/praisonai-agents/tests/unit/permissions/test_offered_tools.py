"""The tools a request offers the model, next to the rules of the user."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.permissions.user_rules import let_user_rules_approve, set_user_permissions
from praisonaiagents.tools import execute_command


@pytest.fixture(autouse=True)
def _no_terminal(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "perms"))
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    monkeypatch.chdir(tmp_path)
    previous = set_user_permissions(None)
    yield
    set_user_permissions(previous)


@pytest.fixture
def requests(monkeypatch):
    """The requests a local model server gets; it answers each with a short text."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            seen.append(request)
            reply = {"id": "c", "created": 0, "model": "gpt-4o-mini"}
            if request.get("stream"):
                kind = "text/event-stream"
                chunk = {**reply, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}]}
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
            else:
                kind = "application/json"
                body = json.dumps({**reply, "object": "chat.completion", "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    yield seen
    server.shutdown()
    server.server_close()


def _run(route, **kwargs):
    agent = Agent(name="a", instructions="i", model="gpt-4o-mini", tools=[execute_command],
                  output="silent", **kwargs)
    if route == "sync":
        agent.chat("go")
    elif route == "async":
        asyncio.run(agent.achat("go"))
    else:
        from praisonaiagents import Workflow
        Workflow(steps=[agent]).start("go")


@pytest.mark.parametrize("route", ["sync", "async", "workflow"])
@pytest.mark.parametrize("rules, kwargs, offered", [
    ({}, {}, False),
    ({"bash:git *": "allow"}, {}, True),
    ({"execute_command": "allow"}, {}, True),
    ({"bash:git *": "allow", "execute_command": "deny"}, {}, False),
    ({"bash:git *": "allow"}, {"approval": "safe"}, False),  # chosen in code
])
def test_a_tool_with_an_allowed_call_is_offered(requests, route, rules, kwargs, offered):
    set_user_permissions(rules)
    _run(route, **kwargs)
    assert requests
    names = [tool["function"]["name"] for tool in requests[0].get("tools") or []]
    assert names == (["execute_command"] if offered else [])


@pytest.mark.parametrize("rule, tools", [
    ("*", {"execute_command", "kill_process", "delete_file"}),
    ("bash:git *", {"execute_command"}), ("ba*", {"execute_command"}), ("tool:kill*", {"kill_process"}),
    ("tool:kill_process:*", {"kill_process"}), ("delete:a.txt", {"delete_file"}),
    ("read:*", set()), ("bash", set()),
])
def test_only_tools_the_rule_can_name_are_offered(rule, tools):
    names = ("execute_command", "kill_process", "delete_file")
    set_user_permissions({rule: "allow"})
    agent = Agent(name="a", instructions="i")
    assert {name for name in names if agent._tool_name_allowed(name)} == tools
    before = let_user_rules_approve(False)  # as in a process that serves others
    try:
        assert not any(map(agent._tool_name_allowed, names))
    finally:
        let_user_rules_approve(before)
    set_user_permissions({rule: {"action": "allow", "agent_name": "other"}})
    assert not any(map(Agent(name="a", instructions="i")._tool_name_allowed, names))


def test_no_warning_about_code_execution_that_a_rule_allows(recwarn):
    set_user_permissions({"execute_code": "allow"})
    agent = Agent(name="a", instructions="i", execution=ExecutionConfig(code_execution=True))
    assert agent._tool_name_allowed("execute_code")
    assert not [w for w in recwarn if "execute_code" in str(w.message)]
