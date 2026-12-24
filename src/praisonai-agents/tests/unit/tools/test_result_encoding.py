"""Every path sends the model the same encoding of a tool result (#7570)."""

import asyncio
import dataclasses
import datetime
import json
import threading
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.tools.result_encoding import EMPTY_TOOL_RESULT, serialize_tool_result


class Order(BaseModel):
    name: str
    when: datetime.date


@dataclass
class Point:
    x: int
    y: int


class Color(Enum):
    RED = "red"


class TestSerializeToolResult:
    def test_none_becomes_the_empty_sentence(self):
        assert serialize_tool_result(None) == EMPTY_TOOL_RESULT

    def test_strings_are_json_encoded(self):
        # The native loop contract (test_native_falsey_tool_results) pins
        # string results as JSON, so the shared serialiser keeps it.
        assert serialize_tool_result("plain") == '"plain"'
        assert serialize_tool_result("") == '""'

    def test_json_values_are_unchanged(self):
        assert serialize_tool_result({"ok": True, "items": [1, 2], "none": None}) == (
            '{"ok": true, "items": [1, 2], "none": null}'
        )

    def test_pydantic_model_dumps_as_json(self):
        assert serialize_tool_result(Order(name="a", when=datetime.date(2026, 1, 2))) == (
            '{"name": "a", "when": "2026-01-02"}'
        )

    def test_dataclass_dumps_as_json(self):
        assert serialize_tool_result(Point(1, 2)) == '{"x": 1, "y": 2}'

    def test_datetime_and_decimal_leaves(self):
        assert serialize_tool_result(
            {"at": datetime.datetime(2026, 1, 2, 3, 4), "price": Decimal("1.50")}
        ) == '{"at": "2026-01-02T03:04:00", "price": "1.50"}'

    def test_set_bytes_and_enum_leaves(self):
        # bytes keep their lossless repr (``b'x\\xff'``) instead of a lossy
        # decode, so distinct binary receipts stay distinguishable (review).
        expected = json.dumps({"tags": ["a", "b"], "data": str(b"x\xff"), "c": "red"})
        assert serialize_tool_result({"tags": {"b", "a"}, "data": b"x\xff", "c": Color.RED}) == expected

    def test_non_ascii_keeps_prior_json_escaping(self):
        # The pre-change json.dumps default escaped non-ASCII; a serialisable
        # result must keep the same JSON bytes (review).
        assert serialize_tool_result({"word": "\u00e9"}) == '{"word": "\\u00e9"}'

    def test_nested_dataclass_omits_unset_fields(self):
        @dataclass
        class Partial:
            count: int
            later: str = dataclasses.field(init=False, repr=False)

        @dataclass
        class Outer:
            name: str
            inner: "Point"

        assert serialize_tool_result({"receipt": Partial(0)}) == '{"receipt": {"count": 0}}'
        assert serialize_tool_result(Outer("a", Point(1, 2))) == '{"name": "a", "inner": {"x": 1, "y": 2}}'

    def test_unencodable_value_falls_back_to_text(self):
        # A dict with tuple keys cannot be JSON-encoded; the text fallback
        # keeps the completed tool's result deliverable (Issue #7570 review).
        value = {("k", 1): "v"}
        assert json.loads(serialize_tool_result(value)) == {"result": str(value)}

    def test_recursive_dataclass_falls_back_to_text(self):
        # A self-referential dataclass would recurse forever; the shared
        # serialiser falls back to text instead of turning the review's
        # returned value into a RecursionError.
        @dataclass
        class Node:
            child: object = None

        node = Node()
        node.child = node
        assert json.loads(serialize_tool_result(node)) == {"result": str(node)}

    def test_assigned_init_false_dataclass_field_is_kept(self):
        # init=False fields assigned by __post_init__ or carrying a default
        # hold real values and must not be dropped.
        @dataclass
        class Total:
            base: int
            total: int = dataclasses.field(init=False, default=7)

        @dataclass
        class Computed:
            base: int
            total: int = dataclasses.field(init=False)

            def __post_init__(self):
                self.total = self.base * 2

        assert serialize_tool_result(Total(1)) == '{"base": 1, "total": 7}'
        assert serialize_tool_result(Computed(3)) == '{"base": 3, "total": 6}'

    def test_list_of_models(self):
        assert serialize_tool_result([Order(name="a", when=datetime.date(2026, 1, 2))]) == (
            '[{"name": "a", "when": "2026-01-02"}]'
        )


# --------------------------------------------------------------------------
# What each path really sends
# --------------------------------------------------------------------------

REQUESTS = []


class _Handler(BaseHTTPRequestHandler):
    """Asks for the first tool once, then answers; plain or streamed."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        REQUESTS.append(req)
        if req.get("tools") and not any(m.get("role") == "tool" for m in req["messages"]):
            name = req["tools"][0]["function"]["name"]
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function", "function": {"name": name, "arguments": "{}"}}]}
            finish = "tool_calls"
        else:
            msg, finish = {"role": "assistant", "content": "All done now."}, "stop"
        base = {"id": "c1", "created": 0, "model": "gpt-4o-mini"}
        if req.get("stream"):
            chunks = [{**base, "object": "chat.completion.chunk",
                       "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
                      for delta, reason in ((msg, None), ({}, finish))]
            kind = "text/event-stream"
            body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        else:
            kind = "application/json"
            body = json.dumps({**base, "object": "chat.completion",
                               "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        body = body.encode()
        self.send_response(200)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stub(monkeypatch, tmp_path):
    REQUESTS.clear()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    yield base
    server.shutdown()


WHEN = datetime.date(2026, 1, 2)
VALUES = {
    "none": (None, EMPTY_TOOL_RESULT),
    "text": ("plain", '"plain"'),
    "dict": ({"ok": True}, '{"ok": true}'),
    "date_leaf": ({"at": WHEN}, '{"at": "2026-01-02"}'),
    "model": (Order(name="a", when=WHEN), '{"name": "a", "when": "2026-01-02"}'),
    "dataclass": (Point(1, 2), '{"x": 1, "y": 2}'),
    "models": ([Order(name="a", when=WHEN)], '[{"name": "a", "when": "2026-01-02"}]'),
    "tuple_key": ({("k", 1): "v"}, json.dumps({"result": str({("k", 1): "v"})})),
}


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["chat", "achat", "iter_stream"])
@pytest.mark.parametrize("value, expected", VALUES.values(), ids=VALUES.keys())
def test_every_path_sends_the_same_content(stub, route, mode, value, expected):
    def fetch():
        """Fetch the record."""
        return value

    kw = dict(llm="gpt-4o-mini") if route == "native" else \
        dict(llm="openai/local-model", base_url=stub, api_key="sk-local-fake")
    agent = Agent(name="m", instructions="hi", tools=[fetch], output="silent", **kw)
    if mode == "chat":
        agent.chat("go")
    elif mode == "achat":
        asyncio.run(agent.achat("go"))
    else:
        list(agent.iter_stream("go"))
    sent = [m["content"] for r in REQUESTS for m in r["messages"] if m.get("role") == "tool"]
    assert sent and sent[-1] == expected


def test_async_execution_returns_the_raw_value_like_sync(stub):
    point = Point(1, 2)

    def fetch():
        """Fetch the point."""
        return point

    def nothing():
        """Do nothing."""

    agent = Agent(name="m", instructions="hi", tools=[fetch, nothing], llm="gpt-4o-mini", output="silent")
    assert agent.execute_tool("fetch", {}) is point
    assert asyncio.run(agent.execute_tool_async("fetch", {})) is point
    assert asyncio.run(agent.execute_tool_async("nothing", {})) is None


def test_async_none_result_still_counts_as_progress(stub):
    def save():
        """Save, returning nothing."""

    agent = Agent(name="m", instructions="hi", tools=[save], llm="gpt-4o-mini", output="silent", autonomy=True)
    marked = []
    agent._doom_loop_tracker.mark_progress = marked.append
    assert asyncio.run(agent.execute_tool_async("save", {})) is None
    assert marked == ["tool:save"]


def test_adapter_error_dict_keeps_its_prose():
    from praisonaiagents.llm.adapters import DefaultAdapter

    message = DefaultAdapter().format_tool_result_message("get_order", {"error": "boom"})
    assert message["content"].startswith("Error: boom")


def test_ollama_prose_uses_the_encoding_only_for_non_json_values():
    from praisonaiagents.llm.adapters import OllamaAdapter

    def line(value):
        content = OllamaAdapter().format_tool_result_message("fetch", value)["content"]
        return next(x for x in content.splitlines() if x.startswith("Result: "))

    assert line("plain") == "Result: plain"
    assert line({"ok": True}) == "Result: {'ok': True}"
    assert line(Point(1, 2)) == 'Result: {"x": 1, "y": 2}'
