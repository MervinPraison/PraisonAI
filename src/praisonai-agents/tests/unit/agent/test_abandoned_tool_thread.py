"""An agent that a tool started does no new work once nobody waits for that tool."""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("litellm")

from praisonaiagents import Agent, handoff  # noqa: E402
from praisonaiagents.config.feature_configs import ToolConfig  # noqa: E402
from tests.unit.agent.test_turn_time_limit import ROUTES, _own_home  # noqa: E402,F401  (fixture)

STEPS = 4  # the helper asks for this many tool calls, one after the other
QUIET = 1.0  # long enough for more steps to show up, if there are any


class Model:
    """Asks for ``work`` STEPS times, and for any other tool once."""

    def __init__(self):
        self.requests = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests += 1
                done = sum(m["role"] == "tool" for m in body["messages"])
                names = [t["function"]["name"] for t in body.get("tools") or ()]
                name = next((n for n in names if n != "work"), "work") if names else None
                message, finish = {"role": "assistant", "content": "done"}, "stop"
                if name and done < (STEPS if name == "work" else 1):
                    message = {"role": "assistant", "content": None, "tool_calls": [
                        {"index": 0, "id": f"c{outer.requests}", "type": "function",
                         "function": {"name": name, "arguments": "{}"}}]}
                    finish = "tool_calls"
                base = {"id": "r", "created": 1, "model": body["model"]}
                if body.get("stream"):
                    kind, chunks = "text/event-stream", [(message, None), ({}, finish)]
                    data = b"".join(b"data: " + json.dumps({
                        **base, "object": "chat.completion.chunk",
                        "choices": [{"index": 0, "delta": d, "finish_reason": end}]}).encode() + b"\n\n"
                        for d, end in chunks) + b"data: [DONE]\n\n"
                else:
                    kind = "application/json"
                    data = json.dumps({
                        **base, "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


@pytest.fixture
def model(monkeypatch):
    srv = Model()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", srv.url)
    yield srv
    srv.http.shutdown()
    srv.http.server_close()


class Work:
    """The helper's tool. Its first call holds until ``go`` is set."""

    def __init__(self):
        self.starts, self.running, self.go = 0, threading.Event(), threading.Event()

        def work() -> str:
            """Do one step."""
            self.starts += 1
            self.running.set()
            self.go.wait(20)
            return "step done"

        self.tool = work


def make(model, route, name, **kw):
    options = {} if route == "native" else {"base_url": model.url}
    return Agent(name=name, instructions="x", llm=ROUTES[route], output="silent", **options, **kw)


def pair(model, route, how, work, **kw):
    """An outer agent that reaches ``helper`` through a plain tool or a handoff."""
    helper = make(model, route, "helper", tools=[work.tool])

    def ask_helper() -> str:
        """Ask the helper."""
        return helper.chat("go")

    if how == "tool":
        return helper, make(model, route, "outer", tools=[ask_helper], **kw)
    return helper, make(model, route, "outer", handoffs=[handoff(helper, tool_policy_mode="passthrough")], **kw)


async def until(check, seconds=20):
    end = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < end, "it did not happen in time"
        await asyncio.sleep(0.01)


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("how", ["tool", "handoff"])
def test_cancelled_achat_stops_the_agent_its_tool_started(model, route, how):
    work = Work()
    helper, outer = pair(model, route, how, work)

    async def main():
        task = asyncio.create_task(outer.achat("go"))
        await until(work.running.is_set)
        requests = model.requests
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        work.go.set()  # the step that was running ends by itself
        await until(lambda: helper.last_stop_reason == "cancelled")
        await asyncio.sleep(QUIET)
        return requests

    requests = asyncio.run(main())
    assert work.starts == 1
    assert model.requests == requests
    assert not helper.chat_history or helper.chat_history[-1]["role"] != "user"
    # The next turn of the helper is not affected.
    assert helper.chat("again") == "done"
    assert work.starts > 1


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_timed_out_tool_stops_the_agent_it_started(model, route, mode):
    work = Work()
    helper, outer = pair(model, route, "tool", work, tool_config=ToolConfig(timeout=1))
    out = outer.chat("go") if mode == "chat" else asyncio.run(outer.achat("go"))
    assert out == "done"  # the outer turn goes on with the timeout as the tool's result
    assert work.starts == 1
    work.go.set()
    asyncio.run(until(lambda: helper.last_stop_reason == "cancelled"))
    time.sleep(QUIET)
    assert work.starts == 1


def test_timed_out_async_tool_stops_the_agent_in_its_thread(model):
    work = Work()
    helper = make(model, "native", "helper", tools=[work.tool])

    async def ask_helper() -> str:
        """Ask the helper."""
        return await asyncio.to_thread(helper.chat, "go")

    outer = make(model, "native", "outer", tools=[ask_helper], tool_config=ToolConfig(timeout=1))

    async def main():
        out = await outer.achat("go")
        work.go.set()
        await until(lambda: helper.last_stop_reason == "cancelled")
        await asyncio.sleep(QUIET)
        return out

    assert asyncio.run(main()) == "done"
    assert work.starts == 1


def test_timed_out_coroutine_from_a_sync_wrapper_stops_the_agent_in_its_thread(model):
    work = Work()
    helper = make(model, "native", "helper", tools=[work.tool])

    async def answer() -> str:
        return await asyncio.to_thread(helper.chat, "go")

    def ask_helper():
        """Ask the helper."""
        return answer()  # as FunctionTool.run does for an async function

    outer = make(model, "native", "outer", tools=[ask_helper], tool_config=ToolConfig(timeout=1))

    async def main():
        out = await outer.achat("go")
        work.go.set()
        await until(lambda: helper.last_stop_reason == "cancelled")
        await asyncio.sleep(QUIET)
        return out

    assert asyncio.run(main()) == "done"
    assert work.starts == 1


@pytest.mark.parametrize("mode", ["chat", "achat"])
def test_timed_out_tool_is_not_retried_in_its_thread(model, mode):
    work = Work()

    def flaky() -> str:
        """Fail after a while."""
        work.tool()
        raise ConnectionError("connection refused")

    outer = make(model, "native", "outer", tools=[flaky], tool_config=ToolConfig(timeout=0.5))
    out = outer.chat("go") if mode == "chat" else asyncio.run(outer.achat("go"))
    assert out == "done"
    assert work.starts == 1
    work.go.set()
    time.sleep(3)  # the wait before a retry is one second
    assert work.starts == 1


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_agent_of_an_uncancelled_tool_finishes(model, route):
    work = Work()
    work.go.set()
    _, outer = pair(model, route, "tool", work)
    assert asyncio.run(outer.achat("go")) == "done"
    assert work.starts == STEPS


def test_background_work_of_a_cancelled_tool_goes_on(model):
    from praisonaiagents.background import BackgroundRunner

    work = Work()
    helper = make(model, "native", "helper", tools=[work.tool])

    async def main():
        runner, loop, hold = BackgroundRunner(), asyncio.get_running_loop(), threading.Event()
        jobs = []

        def start_job() -> str:
            """Start the helper in the background."""
            jobs.append(asyncio.run_coroutine_threadsafe(runner.submit_agent(helper, "go"), loop).result(20))
            hold.wait(20)
            return "started"

        outer = make(model, "native", "outer", tools=[start_job])
        task = asyncio.create_task(outer.achat("go"))
        await until(work.running.is_set)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        work.go.set()
        await until(lambda: jobs[0].is_completed)
        hold.set()
        return jobs[0]

    job = asyncio.run(main())
    assert job.status.value == "completed"
    assert work.starts == STEPS
