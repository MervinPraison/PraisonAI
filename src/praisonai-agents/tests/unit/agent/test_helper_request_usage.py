"""cost_summary and max_budget cover the requests an agent's helpers make."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.config.feature_configs import ExecutionConfig, PlanningConfig
from praisonaiagents.errors import BudgetExceededError
from praisonaiagents.guardrails import LLMGuardrail

pytest.importorskip("litellm")
PLAN = '{"name": "p", "description": "d", "steps": [{"description": "write text", "agent": "a"}]}'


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


def lookup(q: str) -> str:
    """Look something up."""
    return "found"


def reply(request):
    text = str(request["messages"])
    if "The answer is polite" in text:
        return "PASS"
    if request.get("tools") and not any(m["role"] == "tool" for m in request["messages"]):
        return [("lookup", {"q": "x"})]
    return PLAN if '"steps"' in text else "hello"


def make_agent(route, server, **kwargs):
    kwargs = {"name": "a", "instructions": "hi", "output": "silent", "rules": False, **kwargs}
    if route == "native":
        return Agent(llm="gpt-4o-mini", **kwargs)
    return Agent(llm="openai/local-model", base_url=server.url, api_key="sk-local", **kwargs)


def assert_all_counted(agent, server, requests):
    assert len(server.requests) == requests
    totals = agent.cost_summary
    assert (totals["llm_calls"], totals["tokens_in"], totals["tokens_out"]) == (
        requests, 10 * requests, 5 * requests)


def run(agent, mode, name="chat"):
    return getattr(agent, name)("go") if mode == "sync" else asyncio.run(getattr(agent, "a" + name)("go"))


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("tools, requests", [(None, 2), ([lookup], 3)])
def test_text_guardrail(model_server, route, mode, tools, requests):
    server = model_server(reply)
    agent = make_agent(route, server, guardrails="The answer is polite", tools=tools)

    assert run(agent, mode) == "hello"
    assert_all_counted(agent, server, requests)


@pytest.mark.parametrize("route", ["native", "litellm"])
def test_shared_guardrail_object_counts_for_the_agent_that_asks(model_server, route):
    from praisonaiagents.llm import LLM

    server = model_server(reply)
    guardrail = LLMGuardrail("The answer is polite", llm=LLM(model="openai/judge", base_url=server.url, api_key="k"))
    agents = [make_agent(route, server, name=name, guardrails=guardrail) for name in ("a", "b")]

    for agent in agents:
        server.requests.clear()
        assert agent.chat("go") == "hello"
        # The object also screens the prompt: input check, answer, output check.
        assert_all_counted(agent, server, 3)


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_task_guardrail(model_server, route, mode):
    server = model_server(reply)
    agent = make_agent(route, server)
    task = Task(name="t", description="go", expected_output="text", agent=agent, guardrails="The answer is polite")
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    team.start() if mode == "sync" else asyncio.run(team.astart())
    assert_all_counted(agent, server, 2)


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("planning, requests", [
    (True, 2), (PlanningConfig(llm="openai/planner"), 2), (PlanningConfig(tools=[lookup]), 3)])
def test_planner(model_server, route, planning, requests):
    server = model_server(reply)
    agent = make_agent(route, server, planning=planning)

    assert agent.start("go") == "hello"
    assert_all_counted(agent, server, requests)


@pytest.mark.parametrize("verdict", ["PASS", "FAIL: rude"])
def test_guardrail_that_spends_the_budget_is_used_and_nothing_more_is_sent(model_server, verdict):
    server = model_server(lambda request: verdict if "The answer is polite" in str(request["messages"]) else "hello")
    probe = make_agent("litellm", server)
    probe.chat("go")
    one_request = probe.cost_summary["cost"]
    server.requests.clear()
    agent = make_agent("litellm", server, guardrails="The answer is polite",
                       execution=ExecutionConfig(max_budget=1.5 * one_request))

    if verdict == "PASS":
        assert agent.chat("go") == "hello"
    with pytest.raises(BudgetExceededError):
        agent.chat("again")
    assert len(server.requests) == 2


def test_research_that_spends_the_budget_stops(model_server):
    server = model_server(reply)
    probe = make_agent("litellm", server)
    probe.chat("go")
    one_request = probe.cost_summary["cost"]
    server.requests.clear()
    agent = make_agent("litellm", server, planning=PlanningConfig(tools=[lookup]),
                       execution=ExecutionConfig(max_budget=1.5 * one_request))

    with pytest.raises(BudgetExceededError):
        agent.start("go")
    assert len(server.requests) == 2
