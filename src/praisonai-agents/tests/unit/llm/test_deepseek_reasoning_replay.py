"""DeepSeek answers 400 to a tool turn that comes back without its ``reasoning_content``."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent

pytest.importorskip("litellm")


class _ThinkingServer(BaseHTTPRequestHandler):
    """Asks for the tool twice, each time with reasoning, then answers."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append(body)
        # Tool results since the last question: the rounds of the running turn.
        rounds = 0
        for message in body["messages"]:
            rounds = {"user": 0, "tool": rounds + 1}.get(message["role"], rounds)
        turns = [m for m in body["messages"] if m.get("tool_calls")]
        answers = [m for m in body["messages"] if m["role"] == "assistant"]
        if self.server.strict and not all(m.get("reasoning_content") for m in answers):
            return self._send(400, "application/json", json.dumps({"error": {
                "message": "The reasoning_content in the thinking mode must be passed back to the API.",
                "type": "invalid_request_error"}}))
        if rounds == 2:
            parts, finish = [{"content": "done"}], "stop"
        else:
            call_id = f"call{len(turns)}"
            call = {"index": 0, "id": call_id, "type": "function",
                    "function": {"name": "lookup", "arguments": json.dumps({"key": call_id})}}
            parts = [{"reasoning_content": "thought "}, {"reasoning_content": call_id}, {"tool_calls": [call]}]
            finish = "tool_calls"
        base = {"id": "x", "created": 1, "model": body["model"]}
        if body.get("stream"):
            chunks = [{**base, "object": "chat.completion.chunk", "choices": [
                {"index": 0, "delta": delta, "finish_reason": reason}]}
                for delta, reason in [*((part, None) for part in parts), ({}, finish)]]
            return self._send(200, "text/event-stream", "".join(
                f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n")
        message = {"role": "assistant", "content": None}
        for part in parts:
            for key, value in part.items():
                message[key] = message[key] + value if message.get(key) else value
        self._send(200, "application/json", json.dumps({
            **base, "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}))

    def _send(self, status, kind, text):
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.chdir(tmp_path)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ThinkingServer)
    httpd.seen, httpd.strict = [], True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _reasoning(server):
    """What the last request sent back, one entry for each assistant message."""
    return [m.get("reasoning_content") for m in server.seen[-1]["messages"] if m["role"] == "assistant"]


def _agent(server, model, **options):
    def lookup(key: str) -> str:
        """Look up a key."""
        return f"value of {key}"

    return Agent(name="a", instructions="Use the tool.", tools=[lookup], llm={
        "model": model, "api_key": "k", "base_url": f"http://127.0.0.1:{server.server_port}", "max_retries": 0}, **options)


ASK = {
    "chat": lambda agent: agent.chat("go", stream=False),
    "chat, streamed": lambda agent: agent.chat("go", stream=True),
    "start, streamed": lambda agent: "".join(agent.start("go", stream=True)),
    "achat": lambda agent: asyncio.run(agent.achat("go")),
    "achat, streamed": lambda agent: asyncio.run(agent.llm_instance.get_response_async(
        "go", tools=agent.tools, execute_tool_fn=agent.execute_tool, stream=True, verbose=False)),
}


@pytest.mark.parametrize("way", ASK)
def test_the_reasoning_of_a_tool_turn_goes_back_to_deepseek(server, way):
    assert ASK[way](_agent(server, "deepseek/deepseek-flash")) == "done"
    assert len(server.seen) == 3
    assert _reasoning(server) == ["thought call0", "thought call1"]


def test_the_stream_that_cannot_carry_tools_sends_it_too(server, monkeypatch):
    agent = _agent(server, "deepseek/deepseek-flash")
    monkeypatch.setattr(agent.llm_instance, "_supports_streaming_tools", lambda: False)
    assert "".join(agent.start("go", stream=True)) == "done"
    assert _reasoning(server) == ["thought call0", "thought call1"]


def test_the_next_question_sends_the_reasoning_of_earlier_tool_turns(server):
    agent = _agent(server, "together_ai/deepseek-ai/DeepSeek-V4.1-Flash")
    assert agent.chat("go", stream=False) == "done"
    assert agent.chat("again", stream=False) == "done"
    # The history keeps no reasoning of a final answer: a space takes its place.
    assert _reasoning(server) == ["thought call0", "thought call1", " ", "thought call2", "thought call3"]


def test_a_resumed_session_can_go_on(server):
    for question in ("go", "again"):
        agent = _agent(server, "deepseek/deepseek-flash", memory={"session_id": "s1"})
        assert agent.chat(question, stream=False) == "done"
    assert any(m.get("content") == "go" for m in server.seen[-1]["messages"])


@pytest.mark.parametrize("way", ["chat", "start, streamed"])
def test_other_providers_do_not_get_the_field(server, way):
    server.strict = False
    assert ASK[way](_agent(server, "xai/grok-4.7")) == "done"
    assert len(server.seen) == 3
    assert "reasoning_content" not in json.dumps(server.seen)


def test_reasoning_of_another_model_does_not_go_to_deepseek(server):
    server.strict = False
    agent = _agent(server, "xai/grok-4.7")
    assert agent.chat("go", stream=False) == "done"
    agent.llm_instance.model = "deepseek/deepseek-flash"
    assert agent.chat("again", stream=False) == "done"
    assert _reasoning(server) == [" ", " ", " ", "thought call2", "thought call3"]


def test_reasoning_between_two_calls_that_share_an_index_keeps_them_apart():
    from types import SimpleNamespace as NS

    from praisonaiagents.llm.llm import LLM

    llm = LLM(model="deepseek/deepseek-flash", api_key="k")

    def delta(call_id=None, name=None, arguments=None, reasoning=None):
        calls = [NS(index=0, id=call_id, function=NS(name=name, arguments=arguments))] if arguments else None
        return NS(content=None, reasoning_content=reasoning, tool_calls=calls)

    calls = []
    for part in (delta("a", "lookup", "{}"), delta("b", "lookup", '{"x":'), delta(reasoning="hm"), delta(arguments="1}")):
        _, calls = llm._process_stream_delta(part, "", calls, [{"type": "function"}])

    assert [c["function"]["arguments"] for c in calls] == ["{}", '{"x":1}']
    assert calls.reasoning == "hm"


def test_a_trace_does_not_hold_the_kept_reasoning(server):
    from praisonaiagents.trace.context_events import ContextTraceEmitter, trace_context

    class Sink:
        def __init__(self):
            self.events = []

        def emit(self, event):
            self.events.append(event)

        def flush(self):
            pass

        def close(self):
            pass

    sink = Sink()
    with trace_context(ContextTraceEmitter(sink=sink, session_id="s", enabled=True)):
        assert _agent(server, "deepseek/deepseek-flash").chat("go", stream=False) == "done"
    assert sink.events
    assert "_reasoning_content" not in repr([e.data for e in sink.events])
