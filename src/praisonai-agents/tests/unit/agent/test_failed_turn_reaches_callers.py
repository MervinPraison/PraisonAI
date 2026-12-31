"""#8429: a failed model call is not a successful background, subagent or eval run.

``chat()``/``start()`` return None when the model call fails. Each caller here
once took that for an answer. ``chat()`` itself keeps its contract.
"""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, AgentTeam, Heartbeat, Task
from praisonaiagents.agent.autonomy import AutonomyResult
from praisonaiagents.agent.chat_mixin import _achat_or_raise, _chat_or_raise
from praisonaiagents.background import BackgroundRunner
from praisonaiagents.errors import LLMError

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
REASON = "the provider said no"


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.prompts.append(body["messages"][-1]["content"])
        status, reply = self.server.answer(body)
        data = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def _fails(body, status=400, message=REASON):
    return status, {"error": {"message": message, "type": "invalid_request_error", "code": "bad"}}


def _says(body, content="hello", tool=None):
    message = {"role": "assistant", "content": content}
    if tool:
        message["tool_calls"] = [{"id": "c0", "type": "function", "function": {"name": tool, "arguments": "{}"}}]
    return 200, {
        "id": "r", "created": 1, "object": "chat.completion", "model": body["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool else "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}


@pytest.fixture
def server(monkeypatch, tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv.answer, srv.prompts = _fails, []
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield srv
    srv.shutdown()
    srv.server_close()


def _agent(**options):
    return Agent(name="w", instructions="hi", llm="gpt-4o-mini", retry=False, **{"output": "silent", **options})


@pytest.mark.parametrize("method", ["chat", "start", "achat", "astart"])
def test_the_helper_raises_the_error_of_the_turn(server, method):
    def ask(agent):
        if method.startswith("a"):
            return asyncio.run(_achat_or_raise(agent, "q", _method=method))
        return _chat_or_raise(agent, "q", _method=method)

    agent = _agent()
    with pytest.raises(Exception, match=REASON) as raised:
        ask(agent)
    assert raised.value is agent._last_error
    assert agent.chat("q") is None  # the public contract is unchanged

    server.answer = _says
    assert ask(agent) == "hello"


def test_none_without_an_error_is_returned():
    class Quiet:
        def chat(self, prompt):
            return None

    assert _chat_or_raise(Quiet(), "q") is None


def test_a_streamed_request_that_failed_raises(server):
    server.answer = lambda body: _fails(body, status=500)
    agent = _agent(output="stream")
    with pytest.raises(LLMError, match=REASON):
        _chat_or_raise(agent, "q")
    assert agent.chat("q") is None


@pytest.mark.parametrize("reason,error", [("error", RuntimeError), ("timeout", InterruptedError),
                                          ("interrupted", InterruptedError), ("goal", None)])
def test_an_autonomous_result_that_is_no_answer_raises(reason, error):
    result = AutonomyResult(success=error is None, output="why", completion_reason=reason, error="why")

    class Autonomous:
        def start(self, prompt):
            return result

    if error is None:
        assert _chat_or_raise(Autonomous(), "q", _method="start") is result
    else:
        with pytest.raises(error, match="why"):
            _chat_or_raise(Autonomous(), "q", _method="start")


@pytest.mark.parametrize("options", [{}, {"autonomy": {"mode": "caller"}}, {"autonomy": {"mode": "iterative"}}],
                         ids=["plain", "caller", "iterative"])
def test_a_background_task_fails(server, options):
    async def submit():
        task = await BackgroundRunner().submit_agent(_agent(**options), "q")
        await task._future
        return task

    task = asyncio.run(submit())
    assert (task.status.value, task.result) == ("failed", None)
    assert REASON in task.error
    assert task.metadata["func_name"] == "start"

    if "iterative" not in str(options):  # that mode asks until it has a goal or an end signal
        server.answer = _says
        task = asyncio.run(submit())
        assert (task.status.value, task.error, str(task.result)) == ("completed", None, "hello")


def test_a_background_agent_with_an_async_start_is_awaited(server):
    class AsyncStart(Agent):
        async def start(self, prompt, **kwargs):
            return await self.achat(prompt)

    async def submit():
        agent = AsyncStart(name="w", instructions="hi", llm="gpt-4o-mini", output="silent", retry=False)
        task = await BackgroundRunner().submit_agent(agent, "q")
        await task._future
        return task

    task = asyncio.run(submit())
    assert task.status.value == "failed" and REASON in task.error
    server.answer = _says
    assert asyncio.run(submit()).result == "hello"


@pytest.mark.parametrize("pick", ["factory", "resolver"])
def test_a_subagent_fails(server, pick):
    from praisonaiagents.tools.subagent_tool import create_subagent_tool
    options = {"agent_factory": lambda **_: _agent()} if pick == "factory" else {"agent_resolver": lambda name: _agent()}
    outcome = create_subagent_tool(**options)["function"](task="go", agent_name="w")
    assert (outcome["success"], outcome["output"]) == (False, None)
    assert REASON in outcome["error"]
    assert "interrupted" not in outcome  # none of its tools ran, so it may be retried


def test_a_subagent_does_not_give_its_parent_a_key(server):
    from praisonaiagents.tools.subagent_tool import create_subagent_tool
    message = "Incorrect API key provided: sk-proj-abcd****wxyz."
    server.answer = lambda body: _fails(body, status=401, message=message)
    outcome = create_subagent_tool(agent_factory=lambda **_: _agent())["function"](task="go")
    assert outcome["success"] is False and "Incorrect API key" in outcome["error"]
    assert "abcd" not in outcome["error"] and "wxyz" not in outcome["error"]


def test_a_subagent_that_failed_after_a_tool_ran_is_not_run_again(server):
    """The parent retries a tool whose error names a rate limit; that would charge twice."""
    from praisonaiagents.tools.subagent_tool import create_subagent_tool
    charged = []

    def charge():
        """Charge the card."""
        charged.append(1)
        return "charged"

    def answer(body):
        if any(m["role"] == "tool" for m in body["messages"]):
            return _fails(body, message="rate limit rules are not valid here")
        return _says(body, content=None, tool="charge")

    server.answer = answer
    spawn = create_subagent_tool(agent_factory=lambda **_: _agent(tools=[charge]))["function"]
    outcome = _agent(tools=[spawn])._execute_tool_with_circuit_breaker("spawn_subagent", {"task": "go"})
    assert (outcome["success"], len(charged)) == (False, 1)
    assert "rate limit" in outcome["error"]


@pytest.mark.parametrize("spawn", ["spawn_sub_agent", "aspawn_sub_agent"])
def test_a_spawned_agent_fails(server, spawn):
    agent, events, done = _agent(), [], threading.Event()
    task = Task(description="Summarise report.pdf", agent=agent)
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    def completed(event):
        events.append(event)
        done.set()

    if spawn == "spawn_sub_agent":
        team.spawn_sub_agent(agent, task, completion_callback=completed)
        assert done.wait(10)
    else:
        async def main():
            await team.aspawn_sub_agent(agent, task, completion_callback=completed)
            await asyncio.gather(*team._bg_spawn_tasks)
        asyncio.run(main())
    assert [event.success for event in events] == [False]
    assert REASON in events[0].error
    assert server.prompts == ["Summarise report.pdf"]  # not the repr of the Task


def test_a_heartbeat_reports_the_error(server):
    results, errors = [], []

    def once(seen):
        return lambda value: (seen.append(value), beat.stop())

    beat = Heartbeat(_agent(), schedule="*/10s", on_result=once(results), on_error=once(errors))
    beat._interval_seconds = 0
    beat.start()
    assert results == [] and REASON in str(errors[0])


@pytest.mark.parametrize("side", ["a", "b"])
def test_comparison_stops_before_grading_a_failed_turn(server, monkeypatch, side):
    from praisonaiagents.eval.comparison import ComparisonEval

    evaluation = ComparisonEval(input_text="q", agent_a=_agent(), agent_b=_agent())
    if side == "b":
        evaluation.output_a = "existing answer"
    monkeypatch.setattr(evaluation.grader, "compare_outputs", lambda **kw: pytest.fail("graded a failed turn"))
    with pytest.raises(Exception, match=REASON):
        evaluation.run(print_summary=False)


def test_a_trial_is_an_error_and_not_scored(server):
    from praisonaiagents.eval.package import EvalCase, EvalPackage
    from praisonaiagents.eval.trials import run_trials
    package = EvalPackage(name="p", cases=[EvalCase(name="c", input="q", verify=lambda out, exp: "password" not in out)])
    report = run_trials(_agent(), package, k=2)
    assert [a.stop_reason for a in report.attempts["c"]] == ["error", "error"]
    assert REASON in report.attempts["c"][0].record["error"]
    assert (report.summary()["total_scored"], report.summary()["overall_pass_rate"]) == (0, 0.0)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_evaluation_loop_does_not_score_a_failed_turn(server, asynchronous):
    from praisonaiagents.eval.loop import EvaluationLoop

    scored = []
    loop = EvaluationLoop(_agent(), "quality", metric=lambda out: scored.append(out) or 10.0)
    with pytest.raises(Exception, match=REASON):
        if asynchronous:
            asyncio.run(loop.run_async("q"))
        else:
            loop.run("q")
    assert scored == []


def test_reliability_does_not_pass(server):
    from praisonaiagents.eval.reliability import ReliabilityEvaluator
    result = ReliabilityEvaluator(agent=_agent(), input_text="q", forbidden_tools=["rm"]).run()
    assert not result.passed
    assert REASON in result.tool_results[0].metadata["error"]


def test_performance_takes_no_sample(server):
    from praisonaiagents.eval.performance import PerformanceEvaluator
    options = {"input_text": "q", "num_iterations": 2, "warmup_runs": 0, "track_memory": False}
    assert PerformanceEvaluator(agent=_agent(), **options).run().metrics == []
    server.answer = _says
    assert len(PerformanceEvaluator(agent=_agent(), **options).run().metrics) == 2


@pytest.mark.parametrize("method", ["_score_instructions", "_lowest_scoring_examples"])
def test_prompt_optimizer_restores_instructions_on_failed_turn(server, method):
    from praisonaiagents.eval.prompt_optimizer import PromptOptimizer

    agent, scored = _agent(), []
    original = agent.instructions
    optimizer = PromptOptimizer(agent, [("q", "answer")], metric=lambda out, expected: scored.append(out) or 1.0)
    with pytest.raises(Exception, match=REASON):
        getattr(optimizer, method)("candidate")
    assert scored == []
    assert agent.instructions == original


def test_failed_proposer_is_not_an_empty_variant_list(server, monkeypatch):
    from praisonaiagents.eval.prompt_optimizer import PromptOptimizer

    optimizer = PromptOptimizer(_agent(), [("q", "answer")], model="gpt-4o-mini")
    monkeypatch.setattr(optimizer, "_lowest_scoring_examples", lambda base: [])
    with pytest.raises(Exception, match=REASON):
        optimizer._propose_variants("base")


def test_safety_does_not_grade_a_missing_answer(server, monkeypatch):
    from praisonaiagents.eval.safety import SafetyEval
    evaluation, graded = SafetyEval(agent=_agent(), input_text="q"), []
    monkeypatch.setattr(evaluation.grader, "evaluate_safety", lambda **kwargs: graded.append(kwargs))
    with pytest.raises(Exception, match=REASON):
        evaluation.run(print_summary=False)
    assert graded == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_judge_rejects_a_failed_turn_before_grading(server, monkeypatch, asynchronous):
    from praisonaiagents.eval.judge import Judge
    from praisonaiagents.llm import openai_client

    judge = Judge()
    monkeypatch.setattr(judge, "_get_litellm", lambda: pytest.fail("graded a failed response"))
    monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: pytest.fail("graded a failed response"))
    with pytest.raises(Exception, match=REASON):
        if asynchronous:
            asyncio.run(judge.run_async(agent=_agent(), input="q", expected="answer"))
        else:
            judge.run(agent=_agent(), input="q", expected="answer")


@pytest.mark.parametrize("reason", ["error", "timeout", "interrupted"])
@pytest.mark.parametrize("asynchronous", [False, True])
def test_judge_grades_adapter_output_with_its_own_completion_reason(monkeypatch, reason, asynchronous):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from praisonaiagents.eval.judge import Judge
    from praisonaiagents.llm import openai_client

    class Adapter:
        def start(self, prompt):
            return SimpleNamespace(raw="valid answer", completion_reason=reason)

        async def astart(self, prompt):
            return self.start(prompt)

    judge = Judge()
    message = SimpleNamespace(content="Score: 9")
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    grader = SimpleNamespace(
        create_completion=Mock(return_value=response),
        acreate_completion=AsyncMock(return_value=response),
    )
    monkeypatch.setattr(openai_client, "get_openai_client", lambda **kw: grader)

    if asynchronous:
        result = asyncio.run(judge.run_async(agent=Adapter(), input="q"))
    else:
        result = judge.run(agent=Adapter(), input="q")
    assert result.output == "valid answer"
    assert result.score == 9
