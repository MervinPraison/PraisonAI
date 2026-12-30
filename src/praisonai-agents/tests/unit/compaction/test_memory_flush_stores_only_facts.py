"""The memory flush with its real child agent: only what the model stores is kept."""
import asyncio
import http.server
import json
import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.compaction.memory_flush import run_pre_compaction_flush, run_pre_compaction_flush_sync

FACT = "The user's codename is NEBULA-7"
MESSAGES = [
    {"role": "user", "content": "My codename is NEBULA-7"},
    {"role": "assistant", "content": "I will remember it"},
    {"role": "user", "content": "What is the weather like?"},
    {"role": "assistant", "content": "I cannot see it"},
]


@pytest.fixture
def model(monkeypatch):
    """A local stand-in for the OpenAI API. It stores ``facts`` with the tool, then says "ok"."""
    class Model(http.server.BaseHTTPRequestHandler):
        facts = []
        requests = []

        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["content-length"])))
            self.requests.append(body)
            message = {"role": "assistant", "content": "ok"}
            if self.facts and body["messages"][-1]["role"] != "tool":
                message = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"call_{i}", "type": "function", "function": {
                        "name": "store_memory", "arguments": json.dumps({"content": fact})}}
                    for i, fact in enumerate(self.facts)]}
            data = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "message": message,
                             "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.setenv(name, f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    yield Model
    server.shutdown()
    server.server_close()


@pytest.fixture(params=["file", "sqlite"])
def parent(request, tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    memory = {"backend": request.param, "user_id": "alice"}
    if request.param == "sqlite":
        memory["config"] = {"short_db": "s.db", "long_db": "l.db"}
    return Agent(name="parent", instructions="x", model="gpt-4o-mini", memory=memory, output="silent")


async def flush(parent, is_async):
    """Run the flush and return its result and the texts of both tiers."""
    loop, scheduled = asyncio.get_running_loop(), []
    run_in_executor = loop.run_in_executor

    def record(*args):
        scheduled.append(run_in_executor(*args))
        return scheduled[-1]
    loop.run_in_executor = record
    try:
        if is_async:
            result = await run_pre_compaction_flush(parent, MESSAGES)
        else:
            result = run_pre_compaction_flush_sync(parent, MESSAGES)
        # A turn is written by a thread that nothing waits for. Wait here.
        await asyncio.gather(*scheduled, return_exceptions=True)
    finally:
        del loop.run_in_executor
    memory = parent._memory_instance
    return result, [[row["text"] if "text" in row else row["item"]["content"] for row in search("NEBULA-7", limit=50)]
                    for search in (memory.search_long_term, memory.search_short_term)]


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_only_the_fact_is_stored(parent, model, is_async):
    model.facts = [FACT]
    result, (long_term, short_term) = await flush(parent, is_async)
    assert (result.completed, result.reason) == (True, "completed")
    assert long_term == [FACT]
    assert short_term == []


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True])
async def test_nothing_is_stored_when_there_is_no_fact(parent, model, is_async):
    model.facts = []
    result, stored = await flush(parent, is_async)
    assert result.completed and model.requests
    assert stored == [[], []]


def test_a_normal_agent_still_stores_its_turn(parent, model):
    parent.start("My codename is NEBULA-7")
    assert parent._memory_instance.search_long_term("NEBULA-7", limit=5)
