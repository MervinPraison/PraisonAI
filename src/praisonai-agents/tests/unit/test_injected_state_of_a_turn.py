"""What a tool with an ``Injected[AgentState]`` parameter learns about the turn it runs in."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.agent import chat_mixin
from praisonaiagents.model_harness import ScriptedModel, ScriptedToolCall as ToolCall
from praisonaiagents.tools import Injected
from praisonaiagents.tools.injected import AgentState

call = ScriptedModel.tool_call
WAYS = {
    "chat": lambda agent, prompt: agent.chat(prompt),
    "achat": lambda agent, prompt: asyncio.run(agent.achat(prompt)),
    "iter_stream": lambda agent, prompt: "".join(agent.iter_stream(prompt)),
}


@pytest.fixture
def seen():
    return []


@pytest.fixture
def look(seen):
    @tool
    def look(place: str, state: Injected[AgentState]) -> str:
        """Look somewhere."""
        seen.append((place, state.last_user_message, state.last_agent_message, state.previous_tool_results))
        return f"nothing in the {place}"
    return look


@pytest.fixture
def openai_url():
    """A local server that asks for ``look`` twice and then answers."""
    class Model(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["content-length"])))
            asked = max(i for i, m in enumerate(request["messages"]) if m["role"] == "user")
            done = sum(m["role"] == "tool" for m in request["messages"][asked:])
            message, end = {"role": "assistant", "content": "Not found."}, "stop"
            if done < 2:
                place = json.dumps({"place": ["kitchen", "hall"][done]})
                message, end = {"role": "assistant", "content": None, "tool_calls": [
                    {"index": 0, "id": f"c{done}", "type": "function",
                     "function": {"name": "look", "arguments": place}}]}, "tool_calls"
            reply = {"id": "x", "created": 1, "model": request["model"], "object": "chat.completion"}
            if request.get("stream"):
                reply["object"] = "chat.completion.chunk"
                chunks = [dict(reply, choices=[{"index": 0, "delta": d, "finish_reason": f}])
                          for d, f in ((message, None), ({}, end))]
                kind, body = "text/event-stream", "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode()
            else:
                kind = "application/json"
                body = json.dumps(dict(reply, choices=[
                    {"index": 0, "message": message, "finish_reason": end}])).encode()
            self.send_response(200)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("way", WAYS)
def test_results_and_messages(way, look, seen):
    model = ScriptedModel([
        [ToolCall("look", {"place": "kitchen"}), ToolCall("look", {"place": "hall"})],
        call("look", {"place": "garden"}), "Not found.",
        call("look", {"place": "attic"}), "Not there either."])
    agent = Agent(instructions="x", llm=model, tools=[look], output="silent")

    WAYS[way](agent, "Where is the key?")
    WAYS[way](agent, "And upstairs?")

    assert seen == [
        ("kitchen", "Where is the key?", None, []),
        ("hall", "Where is the key?", None, ["nothing in the kitchen"]),
        ("garden", "Where is the key?", None, ["nothing in the kitchen", "nothing in the hall"]),
        ("attic", "And upstairs?", "Not found.", []),
    ]


@pytest.mark.parametrize("way", WAYS)
def test_with_the_openai_client(way, look, seen, openai_url, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", openai_url)
    agent = Agent(instructions="x", llm="gpt-6-luna", tools=[look], output="silent")

    WAYS[way](agent, "Where is the key?")
    WAYS[way](agent, "And upstairs?")

    assert seen == [
        ("kitchen", "Where is the key?", None, []),
        ("hall", "Where is the key?", None, ["nothing in the kitchen"]),
        ("kitchen", "And upstairs?", "Not found.", []),
        ("hall", "And upstairs?", "Not found.", ["nothing in the kitchen"]),
    ]


def test_a_tool_cannot_change_the_list_of_the_turn(seen):
    @tool
    def spoil(state: Injected[AgentState]) -> str:
        """Empty the list."""
        seen.append(list(state.previous_tool_results))
        state.previous_tool_results.clear()
        return "x"

    agent = Agent(instructions="x", tools=[spoil], output="silent",
                  llm=ScriptedModel([call("spoil"), call("spoil"), call("spoil"), "done"]))
    agent.chat("go")
    assert [len(results) for results in seen] == [0, 1, 2]


def test_an_agent_used_by_a_tool_has_results_of_its_own(look, seen):
    inner = Agent(instructions="x", tools=[look], output="silent",
                  llm=ScriptedModel([call("look", {"place": "attic"}), "Nothing."]))

    @tool
    def ask_inner() -> str:
        """Ask the other agent."""
        return inner.chat("Search upstairs")

    outer = Agent(instructions="x", tools=[look, ask_inner], output="silent", llm=ScriptedModel([
        call("look", {"place": "kitchen"}), call("ask_inner"), call("look", {"place": "hall"}), "done"]))
    outer.chat("Where is the key?")

    assert [(place, results) for place, _, _, results in seen] == [
        ("kitchen", []), ("attic", []), ("hall", ["nothing in the kitchen", "Nothing."])]


def test_nothing_is_kept_after_the_turn_or_outside_one(look, seen):
    agent = Agent(instructions="x", tools=[look], output="silent",
                  llm=ScriptedModel([call("look", {"place": "kitchen"}), "done"]))
    before = chat_mixin._turn_loop_guard.get()  # an earlier test may have left one
    agent.chat("go")
    assert chat_mixin._turn_loop_guard.get() is before
    agent.execute_tool("look", {"place": "hall"})
    assert seen[-1][3] == []
