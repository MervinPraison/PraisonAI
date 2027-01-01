"""detect_cycles=False: a handoff back to an agent that waits for it is refused at once."""

import asyncio
import contextvars
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import Handoff, HandoffConfig, HandoffToolPolicy
from praisonaiagents.agent.turn_lock import serial_aturn
from praisonaiagents.errors import HandoffCycleError

TIMEOUT = 8  # the time a refused call must not wait for
class ModelServer:
    """A local OpenAI-compatible server. ``reply(request)`` gives a text or a list of (tool, arguments)."""

    def __init__(self, reply):
        self.requests, outer = [], self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["content-length"])))
                if "messages" not in request:  # the Responses API: the client falls back
                    return self.send_error(404)
                outer.requests.append(request)
                number, answer = len(outer.requests), outer.reply(request)
                message, finish = {"role": "assistant", "content": answer}, "stop"
                if not isinstance(answer, str):
                    message, finish = {"role": "assistant", "content": None, "tool_calls": [
                        {"index": i, "id": f"c{number}_{i}", "type": "function",
                         "function": {"name": name, "arguments": json.dumps(arguments)}}
                        for i, (name, arguments) in enumerate(answer)]}, "tool_calls"
                out = {"id": "x", "created": 0, "model": request["model"],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
                if request.get("stream"):
                    kind, chunk = "text/event-stream", dict(out, object="chat.completion.chunk")
                    chunks = [
                        dict(chunk, choices=[{"index": 0, "delta": message, "finish_reason": None}], usage=None),
                        dict(chunk, choices=[{"index": 0, "delta": {}, "finish_reason": finish}], usage=None),
                        dict(chunk, choices=[])]
                    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
                else:
                    kind = "application/json"
                    body = json.dumps(dict(out, object="chat.completion", choices=[
                        {"index": 0, "message": message, "finish_reason": finish}]))
                self.send_response(200)
                self.send_header("content-type", kind)
                self.send_header("content-length", str(len(body.encode())))
                self.end_headers()
                self.wfile.write(body.encode())

        self.reply = reply
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def model_server(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    servers = []

    def start(reply):
        server = ModelServer(reply)
        servers.append(server)
        for name in ("OPENAI_BASE_URL", "OPENAI_API_BASE"):
            monkeypatch.setenv(name, server.url)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-local")
        return server

    yield start
    for server in servers:
        server.close()


def _config():
    return HandoffConfig(detect_cycles=False, timeout_seconds=TIMEOUT,
                         tool_policy=HandoffToolPolicy(mode="passthrough"))


def _agent(name, handoffs=(), **options):
    return Agent(name=name, instructions=name, output="silent",
                 handoffs=list(handoffs), **{"llm": "gpt-4o-mini", **options})


def _who(request):
    return next(name for name in ("front", "alpha", "beta") if name in str(request["messages"][0]["content"]))


def _call_first_tool(request):
    if any(m["role"] == "tool" for m in request["messages"]):
        return "done"
    return [(request["tools"][0]["function"]["name"], {})]


def _tool_messages(server):
    return [str(m["content"]) for r in server.requests for m in r["messages"] if m["role"] == "tool"]


def _loop(**options):
    """front -> alpha -> beta -> alpha"""
    alpha, beta = _agent("alpha", **options), _agent("beta", **options)
    alpha.handoffs, beta.handoffs = [Handoff(beta, config=_config())], [Handoff(alpha, config=_config())]
    alpha._process_handoffs()
    beta._process_handoffs()
    return _agent("front", [Handoff(alpha, config=_config())], **options)


@pytest.mark.parametrize("entry", ["chat", "achat"])
@pytest.mark.parametrize("route", ["native", "litellm"])
def test_handoff_back_is_refused_at_once(model_server, route, entry):
    if route == "litellm":
        pytest.importorskip("litellm")
    server = model_server(_call_first_tool)
    options = {} if route == "native" else {
        "llm": "openai/local-model", "base_url": server.url, "api_key": "sk-local"}
    front = _loop(**options)

    began = time.monotonic()
    answer = front.chat("go") if entry == "chat" else asyncio.run(front.achat("go"))

    assert time.monotonic() - began < TIMEOUT
    assert answer == "done"
    assert len(server.requests) == 6  # each of the three agents finished its turn
    assert any("alpha is waiting for this handoff" in text for text in _tool_messages(server))


def test_direct_async_handoff_back_is_refused(model_server):
    front, alpha, beta = _agent("front"), _agent("alpha"), _agent("beta")
    raised = []


    # Agents without a model: each turn is a handoff made in code.
    async def alpha_turn(self, prompt, **kwargs):
        return (await alpha.handoff_to_async(beta, "to beta", config=_config())).response

    async def beta_turn(self, prompt, **kwargs):
        try:
            await beta.handoff_to_async(alpha, "back", config=_config())
        except HandoffCycleError as error:
            raised.append(error)
        return "beta is done"

    alpha.achat = serial_aturn(alpha_turn).__get__(alpha)
    beta.achat = serial_aturn(beta_turn).__get__(beta)

    began = time.monotonic()
    result = asyncio.run(front.handoff_to_async(alpha, "go", config=_config()))

    assert result.response == "beta is done"
    assert [e.target_agent for e in raised] == ["alpha"]
    assert time.monotonic() - began < TIMEOUT


def test_a_loop_that_finishes_is_allowed(model_server):
    """alpha asks beta twice; the first handoff has ended when the second starts."""
    def reply(request):
        results = [m for m in request["messages"] if m["role"] == "tool"]
        if _who(request) == "alpha" and len(results) < 2:
            return [(request["tools"][0]["function"]["name"], {})]
        return "done"

    server = model_server(reply)
    alpha = _agent("alpha", [Handoff(_agent("beta"), config=_config())])

    assert _agent("front").handoff_to(alpha, "go", config=_config()).response == "done"
    assert [_who(r) for r in server.requests].count("beta") == 2
    assert all("Handoff successful" in text for text in _tool_messages(server))


def test_a_target_busy_with_an_unrelated_handoff_is_waited_for(model_server):
    busy, release = threading.Event(), threading.Event()

    def reply(request):
        if "first" in str(request["messages"][-1]["content"]):
            busy.set()
            release.wait(5)
        return "done"

    server = model_server(reply)
    front, alpha = _agent("front"), _agent("alpha")
    results = []
    call = lambda prompt: results.append(front.handoff_to(alpha, prompt, config=_config()).success)
    threads = [threading.Thread(target=call, args=(prompt,)) for prompt in ("first", "second")]
    threads[0].start()
    assert busy.wait(5)
    threads[1].start()
    time.sleep(0.2)
    assert len(server.requests) == 1  # the second one queues
    release.set()
    for thread in threads:
        thread.join(5)
    assert results == [True, True]


def test_a_copied_context_may_call_the_target_later(model_server):
    """A context that a tool copied still names alpha after alpha's handoff has ended."""
    contexts = []

    def follow_up() -> str:
        """Plan a second task for alpha."""
        contexts.append(contextvars.copy_context())
        return "planned"

    def reply(request):
        if any(m["role"] == "tool" for m in request["messages"]):
            return "done"
        return [("follow_up", {})]

    model_server(reply)
    front, alpha = _agent("front"), _agent("alpha", tools=[follow_up])
    assert front.handoff_to(alpha, "go", config=_config()).success

    # A second try would only say that the turn's time limit is over; what counts is the refusal.
    handoff = Handoff(alpha, config=_config())
    assert contexts[0].run(handoff._refuse_waiting_target, front) is None


def test_background_task_spawned_in_handoff_is_not_refused(model_server):
    """A detached asyncio.create_task inherits contextvars but is not waited on by alpha."""
    front, alpha = _agent("front"), _agent("alpha")
    bg_tasks = []
    bg_entered = asyncio.Event()
    calls = []

    async def alpha_turn(self, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            async def bg_handoff():
                bg_entered.set()
                return await front.handoff_to_async(alpha, "from-bg", config=_config())

            bg_tasks.append(asyncio.create_task(bg_handoff()))
            await bg_entered.wait()
            # Give the detached task a turn on the event loop while alpha is still running.
            await asyncio.sleep(0.05)
        return f"answered:{prompt}"

    alpha.achat = serial_aturn(alpha_turn).__get__(alpha)

    async def run():
        first = await front.handoff_to_async(alpha, "first", config=_config())
        second = await bg_tasks[0]
        return first, second

    first, second = asyncio.run(run())
    assert first.success and "first" in first.response
    assert second.success and "from-bg" in second.response
    assert len(calls) == 2


def test_awaited_parallel_handoff_back_to_waiting_agent_is_still_refused(model_server):
    """Awaited parallel_handoffs child tasks still inherit waiting-target cycle protection."""
    from praisonaiagents.agent.handoff import parallel_handoffs

    front, alpha, beta = _agent("front"), _agent("alpha"), _agent("beta")

    async def alpha_turn(self, prompt, **kwargs):
        pconfig = HandoffConfig(
            detect_cycles=False,
            timeout_seconds=TIMEOUT,
            allow_parallel=True,
            tool_policy=HandoffToolPolicy(mode="passthrough"),
        )
        results = await parallel_handoffs(alpha, [(beta, "to-beta")], config=pconfig)
        return f"alpha:{results[0].response}"

    async def beta_turn(self, prompt, **kwargs):
        try:
            await beta.handoff_to_async(alpha, "back-to-alpha", config=_config())
        except HandoffCycleError:
            return "refused"
        return "unexpected"

    alpha.achat = serial_aturn(alpha_turn).__get__(alpha)
    beta.achat = serial_aturn(beta_turn).__get__(beta)

    began = time.monotonic()
    result = asyncio.run(front.handoff_to_async(alpha, "go", config=_config()))
    assert result.success
    assert result.response == "alpha:refused"
    assert time.monotonic() - began < TIMEOUT


def test_background_task_not_refused_on_pre_312_wait_task_path(model_server, monkeypatch):
    """Detached background tasks must not inherit waiting marks through _wait_for_handoff task wrapping."""
    import praisonaiagents.agent.handoff as handoff_mod

    monkeypatch.setattr(handoff_mod.sys, "version_info", (3, 11, 18, "final", 0))
    front, alpha = _agent("front"), _agent("alpha")
    bg_tasks = []
    bg_entered = asyncio.Event()
    calls = []

    async def alpha_turn(self, prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            async def bg_handoff():
                bg_entered.set()
                return await front.handoff_to_async(alpha, "from-bg-311", config=_config())

            bg_tasks.append(asyncio.create_task(bg_handoff()))
            await bg_entered.wait()
            await asyncio.sleep(0.05)
        return f"answered:{prompt}"

    alpha.achat = serial_aturn(alpha_turn).__get__(alpha)

    async def run():
        first = await front.handoff_to_async(alpha, "first", config=_config())
        second = await bg_tasks[0]
        return first, second

    first, second = asyncio.run(run())
    assert first.success and "first" in first.response
    assert second.success and "from-bg-311" in second.response
    assert len(calls) == 2

