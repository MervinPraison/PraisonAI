"""A failed team task never starts the agent turn again once a tool has run.

The scripted turns below run a real tool through the agent and then fail the way
``Agent.chat`` does (return None, keep the error), once per turn. So the counts
are the team runner's own, whatever the agent retries inside one turn.
"""

import asyncio
import json

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agents import agents as agents_module
from praisonaiagents.agent.chat_mixin import _enter_turn, _exit_turn
from praisonaiagents.errors import LLMError, ToolExecutionError
from praisonaiagents.llm import LLMResponseError
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.process import Process

pytestmark = [
    pytest.mark.timeout(30),
    pytest.mark.filterwarnings("ignore:.*returning None.*:FutureWarning"),
]

ENTRIES = ["start", "astart", "astart_sync_task"]
PROVIDER_DOWN = LLMError("provider down")
REPORTED = f"LLMError: {PROVIDER_DOWN}"


@pytest.fixture(autouse=True)
def isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)


def scripted_agent(name, *turns):
    """Agent whose n-th turn is ``(tool_runs, outcome)``; the last one repeats."""
    paid = []

    def pay(bill: str) -> str:
        """Pay a bill."""
        paid.append(bill)
        return "paid"

    agent = Agent(name=name, instructions="Pay bills", tools=[pay], output="silent")
    agent.paid, agent.turns = paid, 0

    def next_turn():
        turn = turns[min(agent.turns, len(turns) - 1)]
        agent.turns += 1
        agent._last_error = None
        return turn

    def chat(*args, **kwargs):
        runs, outcome = next_turn()
        turn = _enter_turn(agent, None)
        try:
            for _ in range(runs):
                agent.execute_tool("pay", {"bill": "1"})
            if isinstance(outcome, _Raise):
                raise outcome.error
            return agent._none_after_failed_turn(outcome) if isinstance(outcome, Exception) else outcome
        finally:
            _exit_turn(agent, turn)

    async def achat(*args, **kwargs):
        # A model request always suspends, so the tasks of a parallel batch have
        # all started before the first of them can fail. A fast tool alone may not.
        await asyncio.sleep(0)
        runs, outcome = next_turn()
        turn = _enter_turn(agent, None)
        try:
            for _ in range(runs):
                await agent.execute_tool_async("pay", {"bill": "1"})
            if isinstance(outcome, _Raise):
                raise outcome.error
            return await agent._anone_after_failed_turn(outcome) if isinstance(outcome, Exception) else outcome
        finally:
            _exit_turn(agent, turn)

    agent.chat, agent.achat = chat, achat
    return agent


class _Raise:
    def __init__(self, error):
        self.error = error


def make_task(agent, entry, **kwargs):
    kwargs.setdefault("retry_delay", 0)
    return Task(
        name=agent.name, description="Pay the bill", expected_output="receipt",
        agent=agent, max_retries=3, async_execution=(entry == "astart"), **kwargs,
    )


def run(team, entry, **kwargs):
    return team.start(**kwargs) if entry == "start" else asyncio.run(team.astart(**kwargs))


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("outcome", "reported"),
    [
        (PROVIDER_DOWN, REPORTED),
        (RuntimeError("connection lost"), "RuntimeError: connection lost"),
        (_Raise(RuntimeError("crashed")), "RuntimeError: crashed"),
        (_Raise(ToolExecutionError("second tool timed out")), "second tool timed out"),
        ("", "did not produce any output"),
        (None, "did not produce any output"),
    ],
    ids=["llm-error", "other-error", "raised", "raised-tool-error", "empty", "none"],
)
def test_turn_that_ran_a_tool_is_not_started_again(entry, outcome, reported):
    agent = scripted_agent("payer", (1, outcome))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert agent.paid == ["1"]
    assert agent.turns == 1
    assert task.status == "failed"
    assert result["task_status"] == {task.id: "failed"}
    assert result["task_results"] == {task.id: None}
    assert reported in result["task_errors"][task.id]
    json.dumps(result["task_errors"])


class ProviderError(Exception):
    response = None

    def __init__(self, status_code, code=None):
        super().__init__(f"provider said {status_code}")
        self.status_code, self.code = status_code, code


def wrapped(cause):
    """The way the LLM loop reports a failed request."""
    error = LLMResponseError(f"loop failed: {cause}")
    error.__cause__ = cause
    return error


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "error",
    [
        PROVIDER_DOWN,
        wrapped(PROVIDER_DOWN),
        wrapped(ProviderError(401)),
        wrapped(ProviderError(400)),
        wrapped(ProviderError(429, "insufficient_quota")),
        wrapped(ConnectionResetError("connection reset by peer")),
        LLMError("read timeout", is_retryable=True),
    ],
    ids=["llm-error", "wrapped-llm-error", "auth", "bad-request", "no-credit", "reset", "read-timeout"],
)
def test_permanent_or_replay_unsafe_error_is_not_retried(entry, error):
    agent = scripted_agent("payer", (0, error), (0, "never reached"))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert agent.turns == 1
    assert task._last_error is error
    assert result["task_errors"] == {task.id: f"{type(error).__name__}: {error}"}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    "error",
    [
        LLMError("service unavailable", is_retryable=True),
        wrapped(LLMError("service unavailable", is_retryable=True)),
        wrapped(ProviderError(503)),
        wrapped(ProviderError(429)),
        wrapped(RuntimeError("unknown")),
    ],
    ids=["llm-error", "wrapped-llm-error", "503", "rate-limit", "unknown"],
)
def test_provider_failure_without_a_tool_is_retried(entry, error):
    agent = scripted_agent("payer", (0, error), (1, "receipt"))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry, return_dict=True)

    assert (agent.turns, agent.paid) == (2, ["1"])
    assert task.status == "completed"
    assert result["task_errors"] == {}


@pytest.mark.parametrize("entry", ENTRIES)
def test_retry_rule_ignores_the_error_of_an_overlapping_turn(monkeypatch, entry):
    agent = scripted_agent("payer", (0, PROVIDER_DOWN), (0, "never reached"))
    task = make_task(agent, entry)
    record = agents_module._process_task_result

    def after_another_turn(team, context, output):
        agent._last_error = LLMError("busy", is_retryable=True)
        return record(team, context, output)

    monkeypatch.setattr(agents_module, "_process_task_result", after_another_turn)
    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert agent.turns == 1
    assert result["task_errors"] == {task.id: REPORTED}


@pytest.mark.parametrize("entry", ENTRIES)
def test_task_errors_hides_a_key_the_provider_echoed(entry):
    agent = scripted_agent("payer", (0, LLMError("Incorrect API key provided: sk-proj-abcd****wxyz")))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert "Incorrect API key" in result["task_errors"][task.id]
    assert "sk-proj" not in result["task_errors"][task.id]


@pytest.mark.parametrize("entry", ENTRIES)
def test_raised_llm_error_is_terminal_even_if_retryable(entry):
    agent = scripted_agent("payer", (0, _Raise(LLMError("busy", is_retryable=True))), (0, "never reached"))
    task = make_task(agent, entry)

    with pytest.raises(LLMError, match="busy"):
        run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)
    assert agent.turns == 1


@pytest.mark.parametrize("entry", ENTRIES)
def test_invalid_structured_output_is_retried_and_reported(entry):
    """Documented policy: prose instead of JSON drives the task retry loop."""
    agent = scripted_agent("payer", (0, RuntimeError("blip")), (1, "I paid it"))
    task = make_task(agent, entry, output_json=True)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert agent.turns == 3
    assert "Structured output validation failed" in result["task_errors"][task.id]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("last", ["", None])
def test_task_errors_reports_the_last_attempt(entry, last):
    agent = scripted_agent("payer", (0, _Raise(RuntimeError("blip"))), (0, last))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert agent.turns == 3
    assert result["task_errors"] == {task.id: "RuntimeError: Agent did not produce any output."}


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("first", [None, "", RuntimeError("blip"), _Raise(RuntimeError("blip"))])
def test_attempt_without_a_tool_is_still_retried(entry, first):
    agent = scripted_agent("payer", (0, first), (1, "receipt"))
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry, return_dict=True)

    assert (agent.turns, agent.paid) == (2, ["1"])
    assert task.status == "completed"
    assert not result.get("task_errors")


@pytest.mark.parametrize("entry", ENTRIES)
def test_guardrail_retry_still_runs_after_a_tool(entry):
    agent = scripted_agent("payer", (1, "draft"), (0, "final"))
    task = make_task(agent, entry, guardrail=lambda out: (True, out) if out.raw == "final" else (False, "not final"))

    assert run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry) == "final"
    assert agent.turns == 2


@pytest.mark.parametrize("entry", ENTRIES)
def test_team_may_continue_past_the_failed_task(entry):
    payer = scripted_agent("payer", (1, PROVIDER_DOWN))
    writer = scripted_agent("writer", (0, "report"))
    first = make_task(payer, entry, on_error="continue", skip_on_failure=True)
    second = make_task(writer, entry)

    result = run(
        AgentTeam(agents=[payer, writer], tasks=[first, second], output="silent"), entry, return_dict=True,
    )

    assert payer.paid == ["1"]
    assert result["task_status"] == {first.id: "failed", second.id: "completed"}
    assert result["task_errors"] == {first.id: REPORTED}


def test_parallel_tasks_each_pay_once():
    agents = [scripted_agent(f"payer{i}", (1, PROVIDER_DOWN)) for i in range(3)]
    tasks = [make_task(a, "astart") for a in agents]

    result = run(AgentTeam(agents=agents, tasks=tasks, output="silent"), "astart")

    assert [a.paid for a in agents] == [["1"]] * 3
    assert result["task_errors"] == {t.id: REPORTED for t in tasks}


@pytest.mark.parametrize("entry", ENTRIES)
def test_hierarchical_worker_pays_once(monkeypatch, entry):
    agent = scripted_agent("payer", (1, PROVIDER_DOWN))
    task = make_task(agent, entry)
    team = AgentTeam(
        agents=[agent], tasks=[task], process="hierarchical", manager_llm="gpt-4o-mini", output="silent",
    )

    # A manager that keeps picking the failed worker must not run it again.
    class Pick:
        task_id, agent_name, action = task.id, "payer", "execute"

    async def apick(*args, **kwargs):
        return Pick

    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback", lambda *a, **k: Pick)
    monkeypatch.setattr(Process, "_get_manager_instructions_with_fallback_async", apick)

    result = run(team, entry, return_dict=True)

    assert agent.paid == ["1"]
    assert result["task_status"][task.id] == "failed"
    assert result["task_errors"][task.id] == REPORTED


@pytest.mark.parametrize("entry", ENTRIES)
def test_error_is_cleared_when_the_team_runs_again(entry):
    agent = scripted_agent("payer", (1, PROVIDER_DOWN), (1, "receipt"))
    task = make_task(agent, entry)
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    assert run(team, entry)["task_errors"]
    result = run(team, entry, return_dict=True)

    assert result["task_errors"] == {}
    assert result["task_results"][task.id].raw == "receipt"


@pytest.mark.parametrize("entry", ENTRIES)
def test_empty_reply_after_a_tool_with_a_real_agent_turn(entry):
    pytest.importorskip("litellm")  # ScriptedModel drives the LiteLLM route
    paid = []

    def pay(bill: str) -> str:
        """Pay a bill."""
        paid.append(bill)
        return "paid"

    model = ScriptedModel([ScriptedModel.tool_call("pay", {"bill": "1"}), ""] * 3)
    agent = Agent(name="payer", instructions="Pay bills", llm=model, tools=[pay], output="silent")
    task = make_task(agent, entry)

    result = run(AgentTeam(agents=[agent], tasks=[task], output="silent"), entry)

    assert paid == ["1"]
    assert "did not produce any output" in result["task_errors"][task.id]


@pytest.mark.parametrize("order", [("one", "two"), ("two", "one")])
def test_tool_of_a_parallel_task_does_not_block_a_safe_retry(order):
    """Two tasks share the agent: only the one that ran the tool is final."""
    pytest.importorskip("litellm")  # ScriptedModel drives the LiteLLM route
    paid, asked = [], []

    def pay(bill: str) -> str:
        """Pay a bill."""
        paid.append(bill)
        return "paid"

    def reply(request):
        if "JOB one" in str(request.user_messages[-1]):
            asked.append("one")
            return "" if len(asked) == 1 else "one done"
        return "two done" if request.tool_results else ScriptedModel.tool_call("pay", {"bill": "2"})

    agent = Agent(name="w", instructions="x", llm=ScriptedModel([reply] * 8), tools=[pay], output="silent")
    tasks = [
        Task(name=n, description=f"JOB {n}", expected_output="r", agent=agent,
             async_execution=True, retry_delay=0, on_error="continue")
        for n in order
    ]

    result = run(AgentTeam(agents=[agent], tasks=tasks, output="silent"), "astart", return_dict=True)

    assert set(result["task_status"].values()) == {"completed"}
    assert (len(asked), paid) == (2, ["2"])
    assert result["task_errors"] == {}
