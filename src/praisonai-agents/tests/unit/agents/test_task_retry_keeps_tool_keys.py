"""A tool call that a retried task repeats gets the idempotency key of the first attempt."""

import asyncio
import contextvars
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.durable import RepeatKeys, repeat_key
from praisonaiagents.config import ExecutionConfig

MODES = ["start", "astart"]
TEN, TWENTY = {"invoice": 7, "amount": 10}, {"invoice": 7, "amount": 20}


@pytest.fixture
def paid():
    return []


@pytest.fixture
def pay(paid):
    def pay(invoice: int, amount: int, idempotency_key: str = "") -> str:
        """Pay an invoice."""
        paid.append((amount, idempotency_key))
        return "paid"
    return pay


def _run(agent, mode, attempts=2, runs=1):
    """Run a task whose guardrail accepts only the last of ``attempts`` answers."""
    seen = []

    def check(output):
        seen.append(output)
        return len(seen) % attempts == 0, "Write more"

    for _ in range(runs):
        team = AgentTeam(agents=[agent], output="silent",
                         tasks=[Task(description="Pay invoice 7", agent=agent, guardrail=check, max_retries=5)])
        team.start() if mode == "start" else asyncio.run(team.astart())
    assert len(seen) == attempts * runs


class Scripted(Agent):
    """Makes the tool calls of ``script[n]`` in its n-th turn, without a model."""

    def turn(self, script):
        self.script = iter(script)
        return self

    def chat(self, *args, **kwargs):
        for call in next(self.script):
            self.execute_tool("pay", dict(call))
        return "done"

    async def achat(self, *args, **kwargs):
        for call in next(self.script):
            await self.execute_tool_async("pay", dict(call))
        return "done"


def _scripted(pay, *script):
    return Scripted(name="payer", instructions="x", tools=[pay], output="silent").turn(script)


@pytest.mark.parametrize("mode", MODES)
def test_equal_calls_keep_their_keys_and_differ_from_each_other(pay, paid, mode):
    _run(_scripted(pay, [TEN, TEN], [TEN, TEN], [TEN, TEN]), mode, attempts=3)
    first, second = paid[0], paid[1]
    assert first[1] and second[1] and first != second
    assert paid == [first, second] * 3


@pytest.mark.parametrize("mode", MODES)
def test_a_call_with_other_arguments_is_a_new_call(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TWENTY, TEN]), mode)
    (_, first), (_, other), (_, again) = paid
    assert again == first != other


@pytest.mark.parametrize("mode", MODES)
def test_a_further_equal_call_gets_a_new_key(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TEN, TEN]), mode)
    assert paid[1] == paid[0] != paid[2]


@pytest.mark.parametrize("mode", MODES)
def test_the_next_run_has_its_own_keys(pay, paid, mode):
    _run(_scripted(pay, [TEN], [TEN], [TEN], [TEN]), mode, runs=2)
    assert paid[0] == paid[1] != paid[2] == paid[3]


@pytest.mark.parametrize("mode", MODES)
def test_a_key_from_the_model_wins(pay, paid, mode):
    call = {**TEN, "idempotency_key": "mine"}
    _run(_scripted(pay, [call, call], [call]), mode)
    assert [key for _, key in paid] == ["mine"] * 3


def test_an_attempt_that_still_runs_does_not_take_a_key_from_the_next_one():
    task, late = RepeatKeys(), contextvars.copy_context()
    new = lambda: uuid4().hex  # noqa: E731

    def call():
        return repeat_key("pay", TEN, new)

    first_attempt = task.attempt()
    late.run(first_attempt.__enter__)
    first = late.run(call)
    with task.attempt():
        second_of_late = late.run(call)
        assert call() == first
        assert call() == second_of_late
    late.run(first_attempt.__exit__, None, None, None)


def test_outside_a_task_every_call_has_its_own_key(pay, paid):
    agent = Agent(name="payer", instructions="x", tools=[pay], output="silent")
    agent.execute_tool("pay", dict(TEN))
    asyncio.run(agent.execute_tool_async("pay", dict(TEN)))
    assert paid[0][1] and paid[1][1] and paid[0] != paid[1]


@pytest.fixture
def model():
    """A model server that asks for two equal payments and answers once it has their results."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["content-length"])))
            message, end = {"role": "assistant", "content": "done"}, "stop"
            if req["messages"][-1]["role"] != "tool":
                calls = [{"id": f"call-{len(req['messages'])}-{i}", "type": "function",
                          "function": {"name": "pay", "arguments": json.dumps(TEN)}} for i in range(2)]
                message, end = {"role": "assistant", "content": None, "tool_calls": calls}, "tool_calls"
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": req["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": end}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("route", ["openai", "litellm"])
@pytest.mark.parametrize("durable", [False, True], ids=["plain", "durable"])
def test_whole_turns_on_every_route(model, pay, paid, tmp_path, monkeypatch, mode, route, durable):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", model)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-local-fake")
    llm = "gpt-4o-mini"
    if route == "litellm":
        pytest.importorskip("litellm")
        llm = {"model": "openai/local", "base_url": model, "api_key": "sk-local-fake"}
    agent = Agent(name="payer", instructions="x", llm=llm, tools=[pay], output="silent",
                  execution=ExecutionConfig(durable=True) if durable else None)
    _run(agent, mode)
    assert len(paid) == 4
    assert paid[0][1] and paid[0] != paid[1]
    assert paid[2:] == paid[:2]
