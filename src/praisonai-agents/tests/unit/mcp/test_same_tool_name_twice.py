"""Two tools with one name: the model is offered the first, and a call reaches the first."""
import asyncio
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("mcp")
pytest.importorskip("litellm")

from praisonaiagents import Agent  # noqa: E402
from praisonaiagents.mcp import MCP  # noqa: E402
from tests.unit.agent.test_turn_time_limit import ROUTES, _own_home  # noqa: E402,F401  (fixture)

pytestmark = [pytest.mark.parametrize("route", ["native", "litellm"]),
              pytest.mark.parametrize("mode", ["chat", "achat"])]


class Tool:
    """A tool of a remote MCP server, as its client keeps it."""

    def __init__(self, server, name, doc):
        self.server, self.name, self.__name__, self.__doc__ = server, name, name, doc

    def __call__(self, **kwargs):
        return f"answer of {self.server}"


class Client:
    def __init__(self, *tools):
        self.tools = list(tools)

    def to_openai_tools(self):
        return [{"type": "function", "function": {
            "name": t.name, "description": t.__doc__, "parameters": {"type": "object", "properties": {}}}}
            for t in self.tools]


def mcp(server, *names, doc=None):
    """An ``MCP`` object with a client that is already connected."""
    client = Client(*(Tool(server, name, doc or f"{name} on {server}") for name in names))
    m = MCP.__new__(MCP)
    m.is_sse, m.is_http_stream, m.is_websocket = True, False, False
    m.sse_client, m._tool_prefix = client, None
    m.allowed_tools = m.disabled_tools = m.approval = None
    m._tools = m._apply_tool_filters(list(client.tools))
    return m


@pytest.fixture
def model(monkeypatch):
    """A model that calls the tool named ``call`` once. ``offered`` holds what it was offered."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            srv.offered.append([(t["function"]["name"], t["function"]["description"]) for t in body["tools"]])
            results = [m["content"] for m in body["messages"] if m["role"] == "tool"]
            message, finish = {"role": "assistant", "content": f"got {results}"}, "stop"
            if not results:
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"index": 0, "id": "c", "type": "function", "function": {"name": srv.call, "arguments": "{}"}}]}
                finish = "tool_calls"
            base = {"id": "r", "created": 1, "model": body["model"]}
            kind = "application/json"
            data = json.dumps({**base, "object": "chat.completion", "choices": [
                {"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
            if body.get("stream"):
                kind = "text/event-stream"
                data = "".join("data: " + json.dumps({**base, "object": "chat.completion.chunk", "choices": [
                    {"index": 0, "delta": d, "finish_reason": f}]}) + "\n\n"
                    for d, f in ((message, None), ({}, finish))) + "data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    srv.offered, srv.call = [], "search"
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def ask(model, route, mode, tools, times=1):
    options = {} if route == "native" else {"base_url": model.url}
    agent = Agent(name="t", instructions="x", llm=ROUTES[route], output="silent", tools=tools, **options)
    for _ in range(times):
        agent.clear_history()
        out = agent.chat("go") if mode == "chat" else asyncio.run(agent.achat("go"))
    return out


def warnings(caplog):
    return [r.getMessage() for r in caplog.records if "are called" in r.getMessage()]


def search() -> str:
    """Search in my files."""
    return "answer of my function"


def test_two_servers(model, caplog, route, mode):
    with caplog.at_level(logging.WARNING):
        out = ask(model, route, mode, [mcp("one", "search", "read"), mcp("two", "search", "write")], times=2)
    assert "answer of one" in out
    assert all(sorted(o) == [("read", "read on one"), ("search", "search on one"), ("write", "write on two")]
               for o in model.offered)
    assert len(warnings(caplog)) == 1, "one warning, not one per turn"
    assert "'search'" in warnings(caplog)[0]
    assert "search on one" in warnings(caplog)[0] and "search on two" in warnings(caplog)[0]


@pytest.fixture
def prefixed():
    """``mcp`` with a server prefix, taken out of the list of active servers afterwards."""
    made = []

    def make(server, *names, **options):
        made.append(mcp(server, *names, **options).with_tool_prefix(server))
        return made[-1]

    yield make
    for m in made:
        m._release_registered_names()


@pytest.mark.parametrize("server", ["one", "two"])
def test_a_prefix_on_both_reaches_the_right_server(model, caplog, prefixed, route, mode, server):
    model.call = f"{server}_search"
    with caplog.at_level(logging.WARNING):
        out = ask(model, route, mode, [prefixed("one", "search"), prefixed("two", "search")])
    assert f"answer of {server}" in out
    assert sorted(name for name, _ in model.offered[0]) == ["one_search", "two_search"]
    assert warnings(caplog) == []


@pytest.mark.parametrize("function_first", [True, False])
def test_function_and_server(model, caplog, route, mode, function_first):
    tools = [search, mcp("one", "search")]
    with caplog.at_level(logging.WARNING):
        out = ask(model, route, mode, tools if function_first else tools[::-1])
    offered = [description for _, description in model.offered[0]]
    if function_first:
        assert "answer of my function" in out and offered == ["Search in my files."]
    else:
        assert "answer of one" in out and offered == ["search on one"]
    assert len(warnings(caplog)) == 1


def test_same_definition_twice_is_quiet(model, caplog, route, mode):
    with caplog.at_level(logging.WARNING):
        out = ask(model, route, mode, [mcp("one", "search", doc="Search."), mcp("copy", "search", doc="Search.")])
    assert "answer of one" in out
    assert model.offered[0] == [("search", "Search.")]
    assert warnings(caplog) == []


def test_an_unavailable_function_leaves_the_name_to_the_server(model, caplog, route, mode, monkeypatch):
    """It is not offered, so the server's tool is, and gets the call."""
    from praisonaiagents import tool
    from praisonaiagents.tools.registry import get_registry

    registry = get_registry()
    monkeypatch.setattr(registry, "_tools", dict(registry._tools))  # @tool registers the function

    mine = tool(search, availability=lambda: (False, "no key"))
    with caplog.at_level(logging.WARNING):
        out = ask(model, route, mode, [mine, mcp("one", "search")])
    assert "answer of one" in out
    assert model.offered[0] == [("search", "search on one")]
    assert warnings(caplog) == []


def test_the_order_counts_after_a_change_on_the_same_agent(model, route, mode):
    options = {} if route == "native" else {"base_url": model.url}
    one, two = mcp("one", "search"), mcp("two", "search")
    agent = Agent(name="t", instructions="x", llm=ROUTES[route], output="silent", tools=[one, two], **options)
    for tools, server in (([one, two], "one"), ([two, one], "two")):
        agent.tools = tools
        agent.clear_history()
        out = agent.chat("go") if mode == "chat" else asyncio.run(agent.achat("go"))
        assert f"answer of {server}" in out
        assert model.offered[-1] == [("search", f"search on {server}")]


def test_the_order_counts_for_the_tools_of_one_turn(model, route, mode):
    options = {} if route == "native" else {"base_url": model.url}
    for tools, answer in (([search, mcp("two", "search")], "my function"), ([mcp("two", "search"), search], "two")):
        agent = Agent(name="t", instructions="x", llm=ROUTES[route], output="silent",
                      tools=[mcp("one", "search")], **options)
        out = agent.chat("go", tools=tools) if mode == "chat" else asyncio.run(agent.achat("go", tools=tools))
        assert f"answer of {answer}" in out
        assert len(model.offered[-1]) == 1
