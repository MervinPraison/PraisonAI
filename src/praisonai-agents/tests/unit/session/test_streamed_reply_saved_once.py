"""A streamed reply is stored once when auto_save names the agent's own session."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.session import get_default_session_store
from praisonaiagents.session.store import DefaultSessionStore
from praisonaiagents.tools.call_executor import DeferredToolResult, get_deferred_resolver


class _Model(BaseHTTPRequestHandler):
    """Answers "re: <prompt>", after one call of ``lookup`` if tools are offered."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)  # LiteLLM may try /responses first
            return
        self.server.bodies.append(body)
        # An image from a tool comes as a user message too, with a list as content.
        turn = [m for m in body["messages"] if m["role"] != "user" or isinstance(m["content"], str)]
        prompt = [m["content"] for m in turn if m["role"] == "user"][-1]
        if turn[-1]["content"] == '"wait"':  # the job of the tool ends while the model answers
            get_deferred_resolver().resolve("streamed-job", "found")
        message, finish = {"role": "assistant", "content": f"re: {prompt}"}, "stop"
        if prompt == "fail":
            self.send_error(400)
            return
        if body.get("tools") and turn[-1]["role"] != "tool":
            message, finish = {"role": "assistant", "content": None, "tool_calls": [
                {"index": 0, "id": f"c{len(self.server.bodies)}", "type": "function",
                 "function": {"name": "lookup", "arguments": "{}"}}]}, "tool_calls"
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
                "choices": [{"index": 0, "message": message, "finish_reason": finish}]})
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())


@pytest.fixture
def bodies(monkeypatch, tmp_path):
    http = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    http.bodies = []
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{http.server_address[1]}/v1")
    yield http.bodies
    http.shutdown()
    http.server_close()


def lookup() -> str:
    """Look something up."""
    return "found"


def _agent(session, auto_save=None, llm="gpt-4o-mini", **kwargs):
    return Agent(name="a", instructions="x", llm=llm, output="silent",
                 memory=MemoryConfig(session_id=session, auto_save=auto_save or session), **kwargs)


def _stored(session):
    return [m["content"] for m in get_default_session_store().get_chat_history(session)]


@pytest.mark.parametrize("llm", ["gpt-4o-mini", "openai/gpt-4o-mini"])
@pytest.mark.parametrize("tools", [None, [lookup]], ids=["plain", "tool"])
def test_each_streamed_turn_is_stored_once(bodies, tmp_path, llm, tools):
    session = tmp_path.name
    agent = _agent(session, llm=llm, tools=tools)
    for prompt in ("one", "two"):
        list(agent.iter_stream(prompt))
    middle = ["", '"found"'] if tools else []  # the tool call and its result
    assert _stored(session) == ["one", *middle, "re: one", "two", *middle, "re: two"]


def test_streamed_and_plain_turns_mix_and_resume(bodies, tmp_path):
    session = tmp_path.name
    agent = _agent(session)
    list(agent.start("one", stream=True))
    agent.start("two")
    list(agent.iter_stream("three"))
    turns = ["one", "re: one", "two", "re: two", "three", "re: three"]
    assert _stored(session) == turns
    list(_agent(session).iter_stream("four"))  # a restarted agent sends every message once
    assert [m["content"] for m in bodies[-1]["messages"] if m["role"] != "system"] == [*turns, "four"]


def test_auto_save_still_writes_what_the_stream_did_not_store(bodies, tmp_path, monkeypatch):
    session = tmp_path.name
    list(_agent(session, auto_save=f"{session}-copy").iter_stream("one"))
    assert _stored(session) == _stored(f"{session}-copy") == ["one", "re: one"]

    session += "-refused"
    agent = _agent(session)
    list(agent.iter_stream("fail"))  # its prompt leaves the history again
    list(agent.iter_stream("one"))
    monkeypatch.setattr(DefaultSessionStore, "upsert_partial_assistant_message", lambda *a, **k: False)
    list(agent.iter_stream("two"))
    assert _stored(session) == ["fail", "one", "re: one", "two", "re: two"]


def test_reply_after_a_tool_that_returns_an_image_is_stored_once(bodies, tmp_path):
    def lookup() -> list:
        """Take a picture."""
        return [{"type": "text", "text": "pic"},
                {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}]

    session = tmp_path.name
    list(_agent(session, tools=[lookup]).iter_stream("one"))
    assert _stored(session) == ["one", "", "pic", "re: one"]


def test_late_result_of_a_deferred_tool_is_stored(bodies, tmp_path):
    def lookup():
        """Look something up."""
        return DeferredToolResult("streamed-job", note="wait")

    session = tmp_path.name
    list(_agent(session, tools=[lookup]).iter_stream("one"))
    assert _stored(session) == ["one", "", '"wait"', "re: one", "[deferred:lookup] found"]


@pytest.mark.parametrize("llm", ["gpt-4o-mini", "openai/gpt-4o-mini"])
def test_start_with_stream_saves_the_turn_when_it_ends(bodies, tmp_path, llm):
    session, copy = tmp_path.name, f"{tmp_path.name}-copy"
    agent = _agent(session, copy, llm=llm)
    expected = []
    for prompt in ("one", "two"):
        list(agent.start(prompt, stream=True))
        expected += [prompt, f"re: {prompt}"]
        assert _stored(copy) == _stored(session) == expected
    with agent.ephemeral():
        list(agent.start("three", stream=True))
    assert _stored(copy) == _stored(session) == expected


@pytest.mark.parametrize("ask", [
    lambda agent, prompt: agent.start(prompt),
    lambda agent, prompt: list(agent.start(prompt, stream=True)),
    lambda agent, prompt: list(agent.iter_stream(prompt)),
], ids=["start", "start-stream", "iter_stream"])
def test_a_restarted_agent_adds_only_its_own_turn_to_the_copy(bodies, tmp_path, ask):
    session = tmp_path.name
    for prompt in ("one", "two", "three"):
        ask(_agent(session, auto_save=f"{session}-copy"), prompt)
    turns = ["one", "re: one", "two", "re: two", "three", "re: three"]
    assert _stored(session) == _stored(f"{session}-copy") == turns


def test_a_copy_that_starts_later_holds_the_whole_session(bodies, tmp_path):
    session = tmp_path.name
    _agent(session).start("one")
    _agent(session, auto_save=f"{session}-copy").start("two")
    assert _stored(f"{session}-copy") == ["one", "re: one", "two", "re: two"]


def test_a_repeated_exchange_does_not_hide_turns_the_copy_lacks(bodies, tmp_path):
    session, copy = tmp_path.name, f"{tmp_path.name}-copy"
    for prompt in ("one", "ping"):
        _agent(session, auto_save=copy).start(prompt)
    for prompt in ("status", "ping"):
        _agent(session).start(prompt)
    _agent(session, auto_save=copy).start("two")
    assert _stored(copy) == _stored(session)


def test_the_copy_does_not_replace_the_compaction_view_of_the_session(bodies, tmp_path):
    session = tmp_path.name
    for prompt in ("one", "two"):
        agent = _agent(session, auto_save=f"{session}-copy")
        agent.start(prompt)
    assert agent._compaction_view[0] == session
