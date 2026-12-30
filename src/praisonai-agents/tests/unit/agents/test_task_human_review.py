"""A person can be required to sign off a task's OUTPUT.

Two things already existed and neither did this: the approval system gates a
TOOL CALL, and guardrails validate automatically. Nothing let an orchestrator
say "a person must approve this before the next task consumes it".
"""
import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.model_harness import ScriptedModel


class _Backend:
    def __init__(self, approved, reason=None):
        self.approved = approved
        self.reason = reason
        self.requests = []

    def request_approval_sync(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason=self.reason)

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.fixture(autouse=True)
def _restore_global_approval_backend():
    """Keep this file's ``set_backend`` calls from escaping it.

    Every test here installs a ``_Backend`` on the PROCESS-GLOBAL approval
    registry via ``set_backend`` but never cleared it, so the last backend
    leaked into later files -- e.g. ``tests/unit/skills/test_approval_scoping.py``
    asserts ``registry._global_backend is None`` and failed when this file ran
    first. Snapshot and restore the global backend around each test.
    """
    registry = get_approval_registry()
    saved = registry._global_backend
    try:
        yield
    finally:
        registry._global_backend = saved


@pytest.fixture
def team():
    return AgentTeam(agents=[Agent(name="a", instructions="x", llm="gpt-4o")])


def _task(**kwargs):
    task = Task(description="d", expected_output="e", **kwargs)
    task.retry_count, task.max_retries = 0, 2
    return task


class TestReview:
    def test_a_rejection_retries_and_carries_the_reason(self, team):
        get_approval_registry().set_backend(_Backend(False, "needs a citation"))
        task = _task(human_input=True)
        _, should_retry = team._apply_human_review(task, "t1", "draft")
        assert should_retry is True
        # The feedback must be the SAME shape the guardrail retry writes, because
        # Process._build_task_context indexes feedback['validation_response'].
        assert isinstance(task.validation_feedback, dict)
        assert task.validation_feedback["validation_response"] == "needs a citation"
        assert task.retry_count == 1

    def test_the_rejection_feedback_is_consumable_by_the_process_engine(self, team):
        # A bare string here would raise the moment the workflow engine indexed
        # feedback['validation_response']; assert the reason survives that path.
        from praisonaiagents.process.process import Process

        get_approval_registry().set_backend(_Backend(False, "add a source"))
        task = _task(human_input=True)
        team._apply_human_review(task, "t1", "draft")
        proc = Process.__new__(Process)
        context = proc._build_task_context(task)
        assert "add a source" in context

    def test_an_approval_lets_the_output_through(self, team):
        get_approval_registry().set_backend(_Backend(True))
        task = _task(human_input=True)
        output, should_retry = team._apply_human_review(task, "t1", "draft")
        assert should_retry is False
        assert output == "draft"

    def test_control_a_task_without_human_input_is_never_reviewed(self, team):
        backend = _Backend(False, "would reject")
        get_approval_registry().set_backend(backend)
        task = _task()
        _, should_retry = team._apply_human_review(task, "t1", "draft")
        assert should_retry is False
        assert backend.requests == []

    def test_the_reviewer_sees_the_output(self, team):
        backend = _Backend(True)
        get_approval_registry().set_backend(backend)
        team._apply_human_review(_task(human_input=True), "t1", "the draft text")
        assert "the draft text" in backend.requests[0].arguments["output"]

    def test_a_custom_prompt_reaches_the_reviewer(self, team):
        backend = _Backend(True)
        get_approval_registry().set_backend(backend)
        task = _task(human_input=True, human_review_prompt="Is this legally safe?")
        team._apply_human_review(task, "t1", "draft")
        assert backend.requests[0].context["prompt"] == "Is this legally safe?"


class TestBounds:
    def test_repeated_rejection_stops_at_max_retries(self, team):
        get_approval_registry().set_backend(_Backend(False, "no"))
        task = _task(human_input=True)
        task.retry_count = task.max_retries
        with pytest.raises(Exception, match="rejected by a reviewer"):
            team._apply_human_review(task, "t1", "draft")

    def test_control_a_rejection_within_budget_does_not_raise(self, team):
        get_approval_registry().set_backend(_Backend(False, "no"))
        _, should_retry = team._apply_human_review(_task(human_input=True), "t1", "draft")
        assert should_retry is True


class TestAsync:
    def test_async_review_gates_output_too(self, team):
        # The async task path (arun_task) must also require the sign-off; before
        # the fix it applied the guardrail and released output unreviewed.
        backend = _Backend(False, "not yet")
        get_approval_registry().set_backend(backend)
        task = _task(human_input=True)
        _, should_retry = asyncio.run(
            team._aapply_human_review(task, "t1", "draft")
        )
        assert should_retry is True
        assert backend.requests, "the async path must call the backend"
        assert task.validation_feedback["validation_response"] == "not yet"

    def test_control_async_without_human_input_never_calls_backend(self, team):
        backend = _Backend(False, "would reject")
        get_approval_registry().set_backend(backend)
        _, should_retry = asyncio.run(
            team._aapply_human_review(_task(), "t1", "draft")
        )
        assert should_retry is False
        assert backend.requests == []


class TestDeclaration:
    def test_task_accepts_human_input(self):
        assert Task(description="d", expected_output="e", human_input=True).human_input is True

    def test_control_it_defaults_off(self):
        assert Task(description="d", expected_output="e").human_input is False


@pytest.mark.parametrize("async_execution", [False, True])
@pytest.mark.parametrize("approved", [False, True])
def test_only_human_approved_output_reaches_later_tasks(monkeypatch, tmp_path, async_execution, approved):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="reviewer", instructions="Read fixture", output="silent")
    backend = _Backend(approved)
    get_approval_registry().set_backend(backend)
    observed = []
    draft = Task(
        name="draft", description="Draft", handler=lambda ctx: "candidate",
        human_input=True, output_variable="reviewed", on_error="continue",
        max_retries=0, async_execution=async_execution,
    )
    followup = Task(
        name="followup", description="Follow up",
        handler=lambda ctx: observed.append(ctx.variables.get("reviewed")) or "done",
    )
    team = AgentTeam(agents=[agent], tasks=[draft, followup], output="silent")

    if async_execution:
        asyncio.run(team.astart())
    else:
        team.start()

    assert len(backend.requests) == 1
    assert observed == (["candidate"] if approved else [None])


@pytest.mark.parametrize("async_execution", [False, True])
@pytest.mark.parametrize("max_retries", [1, 2])
def test_exhausted_review_reports_the_reason_in_task_errors(monkeypatch, tmp_path, async_execution, max_retries):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "praisonai"))
    monkeypatch.chdir(tmp_path)
    backend = _Backend(False, "needs a citation")
    get_approval_registry().set_backend(backend)
    model = ScriptedModel(["DRAFT-TEXT"] * max_retries)
    agent = Agent(name="writer", instructions="Write", llm=model, output="silent")
    task = Task(
        description="Write a draft", agent=agent, human_input=True,
        max_retries=max_retries, async_execution=async_execution,
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    result = asyncio.run(team.astart()) if async_execution else team.start()

    assert len(model.requests) == len(backend.requests) == max_retries
    assert result["task_status"] == {task.id: "failed"}
    assert "needs a citation" in result["task_errors"][task.id]
    assert "DRAFT-TEXT" not in result["task_errors"][task.id]
