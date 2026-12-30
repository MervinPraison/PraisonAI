"""An async database adapter sees the same calls from chat() and iter_stream() as from achat()."""
import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent, MemoryConfig
from praisonaiagents.db.protocol import DbMessage

WAYS = {
    "chat": lambda agent, text: agent.chat(text),
    "achat": lambda agent, text: asyncio.run(agent.achat(text)),
    "iter_stream": lambda agent, text: "".join(agent.iter_stream(text)),
    "chat in a running loop": lambda agent, text: asyncio.run(_chat_in_a_loop(agent, text)),
}
EACH_WAY = pytest.mark.parametrize("way", WAYS)
EACH_MODEL = pytest.mark.parametrize("model", ["gpt-4o-mini", "openai/my-model"])


async def _chat_in_a_loop(agent, text):
    return agent.chat(text)


class AsyncAdapter:
    """Has only ``async def`` methods, and like a connection pool it stays on one loop."""

    def __init__(self, history=(), fail=False):
        self.calls, self.places, self.history, self.fail = [], set(), list(history), fail

    async def _record(self, name, *details):
        await asyncio.sleep(0)
        self.calls.append((name, *details))
        self.places.add((threading.current_thread().name, id(asyncio.get_running_loop())))
        if self.fail:
            raise OSError("database is away")

    async def on_agent_start(self, agent_name, session_id, user_id=None, metadata=None):
        await self._record("agent_start")
        return self.history

    async def on_run_start(self, session_id, run_id, input_content=None, metadata=None):
        await self._record("run_start", input_content)

    async def on_user_message(self, session_id, content, metadata=None):
        await self._record("user", content)

    async def on_agent_message(self, session_id, content, metadata=None):
        await self._record("agent", content)

    async def on_assistant_message(self, session_id, content, tool_calls=None, metadata=None):
        await self._record("assistant", len(tool_calls))

    async def on_tool_message(self, session_id, content, tool_call_id, metadata=None):
        await self._record("tool", content)

    async def on_run_end(self, session_id, run_id, output_content=None, status="completed", metrics=None, metadata=None):
        await self._record("run_end", output_content, status)


@pytest.fixture
def server(monkeypatch, tmp_path):
    """A local model. ``state.reply(request)`` gives a text or a list of tool names."""
    from praisonaiagents.llm import openai_client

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
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    for name, value in (("OPENAI_API_KEY", "k"), ("OPENAI_BASE_URL", url), ("OPENAI_API_BASE", url)):
        monkeypatch.setenv(name, value)
    yield state
    http.shutdown()
    http.server_close()


def _agent(db, model="gpt-4o-mini", **options):
    if model != "gpt-4o-mini":
        pytest.importorskip("litellm")
    return Agent(name="a", instructions="x", llm=model, output="silent", memory=MemoryConfig(db=db, session_id="s"), **options)


@EACH_WAY
@EACH_MODEL
@pytest.mark.filterwarnings("error:coroutine .* was never awaited")
def test_every_way_stores_the_conversation(server, way, model):
    db = AsyncAdapter()
    assert WAYS[way](_agent(db, model), "question") == "answer"
    messages = [call for call in db.calls if call[0] in ("agent_start", "user", "agent")]
    assert messages == [("agent_start",), ("user", "question"), ("agent", "answer")]
    if way != "iter_stream":  # a stream records no run, with any adapter
        assert ("run_start", "question") in db.calls and ("run_end", "answer", "completed") in db.calls


@pytest.mark.parametrize("way", ["chat", "iter_stream", "chat in a running loop"])
def test_an_earlier_conversation_is_loaded(server, way):
    db = AsyncAdapter(history=[DbMessage(role="user", content="earlier"), DbMessage(role="assistant", content="yes")])
    WAYS[way](_agent(db), "question")
    assert [m["content"] for m in server.requests[0]["messages"]][-3:] == ["earlier", "yes", "question"]


def test_tool_calls_and_results_are_stored(server):
    def look_up():
        """Look it up."""
        return "FOUND"

    server.reply = lambda request: "answer" if request["messages"][-1]["role"] == "tool" else ["look_up"]
    db = AsyncAdapter()
    _agent(db, tools=[look_up]).chat("question")
    names = [call[0] for call in db.calls]
    assert names == ["agent_start", "run_start", "user", "assistant", "tool", "agent", "run_end"]


def test_all_sync_calls_use_one_loop(server):
    db = AsyncAdapter()
    for way in ("chat", "chat in a running loop", "chat", "iter_stream"):
        WAYS[way](_agent(db), "question")
    others = [threading.Thread(target=_agent(db).chat, args=("question",)) for _ in range(3)]
    for thread in others:
        thread.start()
    for thread in others:
        thread.join(30)
    assert len([call for call in db.calls if call[0] == "agent"]) == 7
    assert [name for name, _ in db.places] == ["praisonai-adapter-loop"]


def test_a_failing_adapter_does_not_stop_the_answer(server, caplog):
    assert _agent(AsyncAdapter(fail=True)).chat("question") == "answer"
    assert "database is away" in caplog.text


def test_a_sync_adapter_stays_on_the_thread_of_the_caller(server, monkeypatch):
    from praisonaiagents.utils import async_bridge

    monkeypatch.setattr(async_bridge, "run_on_adapter_loop", None)  # calling it would fail
    threads = set()

    class SyncAdapter:
        def on_agent_start(self, **details):
            return []

        def on_user_message(self, session_id, content):
            threads.add(threading.current_thread())

        on_agent_message = on_user_message

    assert _agent(SyncAdapter()).chat("question") == "answer"
    assert threads == {threading.current_thread()}
