"""A resumed run repeats an interrupted tool without ``restart_safe`` only if its name clearly reads."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from praisonaiagents import Agent, ExecutionConfig
from praisonaiagents.agent.durable import DurableRunContext
from praisonaiagents.runtime import RunJournal

ARGS = {"amount": 5}


def _tool(name, ran, own_name=None):
    def body(amount: int) -> str:
        """Do it."""
        ran.append(name)
        return "done"

    body.__name__ = name
    if own_name:  # as MCP.with_tool_prefix marks its tools
        body.__original_name__ = own_name
    return body


def _interrupted_run(path, name):
    """A run whose process ended while tool *name* was running."""
    class Killed(BaseException):
        pass

    def die(*_args, **_kwargs):
        raise Killed

    journal = RunJournal(path)
    journal.open_run("run-1", agent="shop", task="go")
    with pytest.raises(Killed):
        DurableRunContext(journal, "run-1", replaying=False).wrap_sync(die)(name, ARGS, tool_call_id="old")
    return journal


@pytest.fixture
def model(monkeypatch):
    """A local model that asks for the tool in ``server.tool`` and then answers."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            last = request["messages"][-1]
            message, reason = {"role": "assistant", "content": "ok"}, "stop"
            if last["role"] == "tool":
                self.server.read.append(last["content"])
            else:
                call = {"name": self.server.tool, "arguments": json.dumps(ARGS)}
                message = {"role": "assistant", "content": None,
                           "tool_calls": [{"id": "new", "type": "function", "function": call}]}
                reason = "tool_calls"
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.read = []
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    for variable in ("OPENAI_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.setenv(variable, f"http://127.0.0.1:{server.server_port}/v1")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("use_async", [False, True], ids=["chat", "achat"])
@pytest.mark.parametrize("name, runs", [("charge_card", 0), ("pay", 0), ("ship_order", 0), ("get_order", 1)])
def test_resumed_turn_does_not_pay_again(tmp_path, model, name, runs, use_async):
    path, ran = str(tmp_path / "journal.db"), []
    _interrupted_run(path, name).close()
    model.tool = name
    agent = Agent(
        name="shop", instructions="test", tools=[_tool(name, ran)],
        llm="gpt-4o-mini",
        execution=ExecutionConfig(durable=True, journal_path=path, resume_run_id="run-1"),
    )

    answer = asyncio.run(agent.achat("go")) if use_async else agent.chat("go", stream=False)

    assert answer == "ok"
    assert len(ran) == runs
    assert ("NotSafelyResumable" in model.read[0]) is not bool(runs)


@pytest.mark.parametrize("name, runs", [
    ("charge", 0), ("transfer_money", 0), ("chargeCard", 0), ("mark_as_read", 0), ("add_to_list", 0),
    ("find_and_pay", 0), ("search_replace", 0), ("check_out", 0), ("getaway_booking", 0), ("get_or_create", 0),
    ("getOrder", 1), ("list_files", 1), ("web_search", 1), ("read-page", 1),
    ("code_read_file", 1), ("todo_list", 1), ("web_crawl", 1), ("code_write_file", 0), ("todo_add", 0),
])
def test_only_a_name_that_clearly_reads_runs_again(name, runs):
    ran, journal = [], _interrupted_run(":memory:", name)
    agent = Agent(name="shop", instructions="test", tools=[_tool(name, ran)])

    DurableRunContext(journal, "run-1", replaying=True).wrap_sync(agent.execute_tool)(name, ARGS, tool_call_id="new")

    assert len(ran) == runs
    journal.close()


@pytest.mark.parametrize("offered, own_name, runs", [
    ("list_charge_card", "charge_card", 0), ("shop_get_order", "get_order", 1),
])
def test_the_prefix_of_an_mcp_server_does_not_count(offered, own_name, runs):
    pytest.importorskip("praisonaiagents.mcp.mcp")
    ran, journal = [], _interrupted_run(":memory:", offered)
    agent = Agent(name="shop", instructions="test", tools=[_tool(offered, ran, own_name)])

    DurableRunContext(journal, "run-1", replaying=True).wrap_sync(agent.execute_tool)(
        offered, ARGS, tool_call_id="new")

    assert len(ran) == runs
    journal.close()
