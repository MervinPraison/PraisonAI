"""EscalationPipeline escalates a failed stage, reports a failed run, and hands on its tools (#8930)."""

import asyncio

import pytest

from praisonaiagents.escalation import EscalationPipeline, EscalationStage
from tests.unit.agent.test_failed_turn_reaches_callers import REASON, _agent, _says, server  # noqa: F401  (fixture)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def deploy():
    """Deploy the app."""


def read_file():
    """Read a file."""


class _Stub:
    """Answers with each of ``replies``, then with the last one again."""

    def __init__(self, *replies):
        self.tools, self.replies, self.seen = [deploy], list(replies), []

    def chat(self, prompt, tools=None):
        self.seen.append(tools)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def _run(agent, stage, tools=None):
    pipeline = EscalationPipeline(agent=agent, tools=tools)
    pipeline.doom_detector.apply_backoff = lambda: 0.0
    return asyncio.run(pipeline.execute_at_stage("go", stage))


@pytest.mark.parametrize("stage", list(EscalationStage))
def test_a_failed_model_call_is_no_success(server, stage):  # noqa: F811
    result = _run(_agent(), stage)
    assert result.success is False
    assert any(REASON in error for error in result.errors)
    if stage < EscalationStage.AUTONOMOUS:
        assert result.escalations > 0


@pytest.mark.parametrize("stage", list(EscalationStage))
def test_an_agent_that_raises_is_no_success(stage):
    result = _run(_Stub(RuntimeError("401 invalid api key")), stage)
    assert result.success is False
    assert "401 invalid api key" in result.errors


def test_a_turn_without_a_reply_is_no_success():
    result = _run(_Stub(None), EscalationStage.AUTONOMOUS)
    assert (result.success, result.errors) == (False, ["Agent produced no output"])


def test_a_cut_turn_ends_the_run():
    """Its tools may have run, and a cancel is not a reason to try harder."""
    agent = _Stub(InterruptedError("cancelled"))
    result = _run(agent, EscalationStage.HEURISTIC)
    assert (result.success, result.errors, len(agent.seen)) == (False, ["cancelled"], 1)


@pytest.mark.parametrize("stage", list(EscalationStage))
def test_an_emptied_tool_list_does_not_offer_the_agents_tools(stage):
    agent = _Stub("done")
    _run(agent, stage, tools=[])
    assert agent.seen == [[]]


def test_a_run_without_an_agent_is_no_success():
    result = _run(None, EscalationStage.AUTONOMOUS)
    assert (result.success, result.errors) == (False, ["Agent not configured"])


def test_a_stage_that_answers_after_a_failure_is_a_success():
    result = _run(_Stub(RuntimeError("down"), "done"), EscalationStage.DIRECT)
    assert (result.success, result.response, result.escalations, result.errors) == (True, "done", 1, [])


@pytest.mark.parametrize("stage,with_tools,without_tools", [
    (EscalationStage.DIRECT, [], []),
    (EscalationStage.HEURISTIC, [read_file], [deploy]),
    (EscalationStage.PLANNED, [read_file], None),  # None: the agent's own tools
    (EscalationStage.AUTONOMOUS, [read_file], None),
])
def test_tools_of_each_stage(stage, with_tools, without_tools):
    for tools, expected in (([read_file], with_tools), (None, without_tools)):
        agent = _Stub("done")
        assert _run(agent, stage, tools).success
        assert agent.seen == [expected]
        assert agent.tools == [deploy]


def test_an_agent_without_tools_is_not_handed_any():
    class Plain:
        def chat(self, prompt):
            return "done"

    for stage in EscalationStage:
        assert _run(Plain(), stage, [read_file]).success


def test_tools_that_reach_the_model(server):  # noqa: F811
    offered = []

    def answer(body):
        offered.append([tool["function"]["name"] for tool in body.get("tools") or ()])
        return _says(body)

    server.answer = answer
    agent = _agent(tools=[deploy])
    for stage in EscalationStage:
        assert _run(agent, stage, [read_file]).response == "hello"
    assert offered == [[], ["read_file"], ["read_file"], ["read_file"]]
