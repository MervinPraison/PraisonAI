"""A turn that a tool error or the loop guard stops keeps the results of the tools that ran."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import ExecutionConfig, MemoryConfig
from praisonaiagents.errors import ToolExecutionError
from praisonaiagents.escalation.loop_guard import GuardAction, LoopGuard, LoopGuardDecision
from praisonaiagents.session import get_default_session_store

WAYS = {
    "chat": lambda agent, text: agent.chat(text),
    "achat": lambda agent, text: asyncio.run(agent.achat(text)),
    "iter_stream": lambda agent, text: "".join(agent.iter_stream(text)),
}
EACH_WAY = pytest.mark.parametrize("way", WAYS)
EACH_MODEL = pytest.mark.parametrize("model", ["gpt-4o-mini", "openai/my-model"])


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A local model. ``state.reply(request)`` gives a text or a list of tool names."""
    from praisonaiagents.llm import openai_client
    from praisonaiagents.session import store as store_module

    state = SimpleNamespace(requests=[], reply=lambda request: "answer")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state.requests.append(request)
            reply, number = state.reply(request), len(state.requests)
            message, end = {"role": "assistant", "content": reply}, "stop"
            if not isinstance(reply, str):
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"index": i, "id": f"call_{number}_{i}", "type": "function",
                     "function": {"name": name, "arguments": "{}"}} for i, name in enumerate(reply)]}
                end = "tool_calls"
            base = {"id": "x", "created": 1, "model": request["model"]}
            if request.get("stream"):
                kind, chunk = "text/event-stream", dict(base, object="chat.completion.chunk")
                data = b"".join(b"data: " + json.dumps(dict(chunk, choices=[choice])).encode() + b"\n\n" for choice in (
                    {"index": 0, "delta": message, "finish_reason": None}, {"index": 0, "delta": {}, "finish_reason": end}))
            else:
                kind = "application/json"
                data = json.dumps(dict(
                    base, object="chat.completion", choices=[{"index": 0, "message": message, "finish_reason": end}],
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{http.server_port}/v1"
    monkeypatch.setattr(openai_client, "_global_client", None)
    monkeypatch.setattr(openai_client, "_global_client_params", None)
    monkeypatch.setattr(store_module, "_default_store", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for name, value in (("OPENAI_API_KEY", "k"), ("OPENAI_BASE_URL", url), ("OPENAI_API_BASE", url)):
        monkeypatch.setenv(name, value)
    yield state
    http.shutdown()
    http.server_close()


def _agent(model, tools, **execution):
    if model != "gpt-4o-mini":
        pytest.importorskip("litellm")
    return Agent(name="a", instructions="x", llm=model, tools=tools, output="silent",
                 memory=MemoryConfig(session_id="s", history=True),
                 execution=ExecutionConfig(max_iter=30, max_tool_calls_per_turn=60, **execution))


def _results(messages):
    """The tool results of a message list, after a check that every call has exactly one."""
    calls = [call["id"] for m in messages for call in m.get("tool_calls") or ()]
    answers = [m for m in messages if m["role"] == "tool"]
    assert sorted(calls) == sorted(m["tool_call_id"] for m in answers) and len(set(calls)) == len(calls)
    results = {m["tool_call_id"]: m["content"] for m in answers}
    return [results[call] for call in calls]


def look_up():
    """Look it up."""
    return "FOUND"


@EACH_WAY
@EACH_MODEL
def test_a_loop_guard_stop_keeps_the_results(server, way, model):
    server.reply = lambda request: ["look_up"]
    agent = _agent(model, [look_up])
    with pytest.raises(ToolExecutionError, match="loop-guard"):
        WAYS[way](agent, "one")
    stored = get_default_session_store().get_chat_history("s")
    server.reply, server.requests[:] = (lambda request: "answer"), []
    assert WAYS[way](agent, "two") == "answer"

    sent = server.requests[0]["messages"]
    *found, stopped = _results(sent)
    assert len(found) == 8 and all("FOUND" in result for result in found)
    assert "The turn was stopped" in stopped and "loop-guard" in stopped
    assert [m["content"] for m in sent if m["role"] == "user"] == ["one", "two"]
    assert _results(stored) == _results(sent)
    assert [m["content"] for m in stored if m["role"] == "user"] == ["one"]


@EACH_WAY
@EACH_MODEL
@pytest.mark.parametrize("parallel", [False, True], ids=["in turn", "parallel"])
def test_the_other_calls_of_the_round_are_answered(server, monkeypatch, way, model, parallel):
    check = LoopGuard.check

    def stop_at_refuse(self, tool_name, args, **options):
        if tool_name == "refuse":
            return LoopGuardDecision(action=GuardAction.HALT, code="test", message="stop here")
        return check(self, tool_name, args, **options)

    def refuse():
        """Never runs."""

    monkeypatch.setattr(LoopGuard, "check", stop_at_refuse)

    server.reply = lambda request: ["look_up", "refuse", "look_up"]
    agent = _agent(model, [look_up, refuse], parallel_tool_calls=parallel)
    with pytest.raises(ToolExecutionError, match="stop here"):
        WAYS[way](agent, "one")
    results = _results(agent.chat_history)
    assert len(results) == 3
    assert "stop here" in results[1]
    assert "FOUND" in results[0]
    if parallel and (way, model) != ("iter_stream", "gpt-4o-mini"):  # that stream runs calls in turn
        assert "FOUND" in results[2]
    assert _results(get_default_session_store().get_chat_history("s")) == results


@EACH_MODEL
def test_an_agent_in_a_tool_keeps_its_own_rounds(server, model):
    inner = Agent(name="inner", instructions="x", llm=model, tools=[look_up], output="silent")

    def ask_inner():
        """Ask the other agent."""
        return inner.chat("inner question")

    def reply(request):
        return ["look_up"] if "inner question" in json.dumps(request["messages"]) else ["ask_inner"]

    server.reply = reply
    agent = _agent(model, [ask_inner])
    with pytest.raises(ToolExecutionError):
        agent.chat("outer question")
    names = [call["function"]["name"] for m in agent.chat_history for call in m.get("tool_calls") or ()]
    assert set(names) == {"ask_inner"}
    _results(agent.chat_history)
    results = _results(inner.chat_history)  # of one or more questions, each stopped at its last call
    assert "FOUND" in results[0] and "The turn was stopped" in results[-1]
    assert all("FOUND" in result or "The turn was stopped" in result for result in results)


@EACH_WAY
def test_an_error_before_the_first_request_keeps_its_own_text(server, monkeypatch, way):
    pytest.importorskip("litellm")
    from praisonaiagents.llm import LLM

    def broken(self, tools):
        raise ToolExecutionError("bad schema", tool_name="look_up")

    agent = _agent("openai/my-model", [look_up])
    monkeypatch.setattr(LLM, "_format_tools_for_litellm", broken)
    with pytest.raises(ToolExecutionError, match="bad schema"):
        WAYS[way](agent, "one")
    assert server.requests == []
