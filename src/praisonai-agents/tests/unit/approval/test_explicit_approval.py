"""Approval gates require an explicit approval."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from praisonaiagents.approval import ApprovalDecision, ApprovalRequest
from praisonaiagents.approval.backends import CallbackBackend
from praisonaiagents.approval.registry import ApprovalRegistry
from praisonaiagents.approval.utils import explicit_approval


@pytest.fixture(autouse=True)
def isolate_approval_state(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praison"))
    monkeypatch.chdir(tmp_path)


def test_explicit_approval_rejects_denial_strings():
    assert explicit_approval(True) is True
    assert explicit_approval("true") is True
    assert explicit_approval("YES") is True
    assert explicit_approval(False) is False
    assert explicit_approval("false") is False
    assert explicit_approval("no") is False
    assert explicit_approval("0") is False
    assert explicit_approval("") is False
    assert explicit_approval(None) is False
    assert explicit_approval("maybe") is False
    assert explicit_approval(object()) is False


def test_approval_decision_coerces_string_denial():
    decision = ApprovalDecision(approved="false", reason="reviewer denied")
    assert decision.approved is False


def test_callback_backend_denies_string_false():
    backend = CallbackBackend(lambda *args: "false")
    request = ApprovalRequest(tool_name="deploy", arguments={}, risk_level="high")
    decision = backend.request_approval_sync(request)
    assert decision.approved is False


@pytest.mark.parametrize("answer", [True, False])
def test_callback_backend_awaits_async_answer(answer):
    async def review(*args):
        return answer

    backend = CallbackBackend(review)
    request = ApprovalRequest(tool_name="deploy", arguments={}, risk_level="high")
    assert backend.request_approval_sync(request).approved is answer


@pytest.mark.parametrize("timeout", [None, 1.0])
def test_callback_backend_awaits_custom_approval_answer(timeout):
    class ApprovalAnswer:
        def __await__(self):
            async def decide():
                return True

            return decide().__await__()

    backend = CallbackBackend(lambda *args: ApprovalAnswer())
    request = ApprovalRequest(tool_name="review", arguments={}, risk_level="high")

    assert backend.request_approval_sync(request, timeout=timeout).approved is True


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("approved", [True, False, "false", None])
def test_registry_needs_explicit_approval_from_custom_decision_object(is_async, approved, monkeypatch):
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    asked = []
    scope = "once" if approved is True else "session"
    answer = SimpleNamespace(approved=approved, scope=scope, reason="From the backend")

    class Backend:
        async def request_approval(self, request):
            asked.append(request.tool_name)
            return answer

    registry = ApprovalRegistry()
    registry.set_backend(Backend())
    def check(decision):
        assert asked == ["deploy"]
        assert decision.approved is (approved is True)
        if isinstance(approved, bool):
            assert decision is answer
        assert registry.is_already_approved("deploy", {}, "ops") is (approved is True)
        assert not registry._is_session_scoped("ops", "deploy", {})

    if is_async:
        async def approve():
            check(await registry.approve_async("ops", "deploy", {}, force=True))

        asyncio.run(approve())
    else:
        check(registry.approve_sync("ops", "deploy", {}, force=True))


@pytest.mark.parametrize("answer, approved", [
    (True, True), ("approved", True), (False, False), ("false", False), ({"approved": False}, False),
])
@pytest.mark.parametrize("is_async", [False, True])
def test_plan_approval_needs_an_explicit_answer(answer, approved, is_async):
    from praisonaiagents.planning import ApprovalCallback, Plan

    async def later():
        return answer

    # A plain function that returns an awaitable is awaited as well.
    callback = ApprovalCallback(approve_fn=lambda plan: later() if is_async else answer)
    assert callback(Plan(name="Release")) is approved
    assert asyncio.run(callback.async_call(Plan(name="Release"))) is approved


@pytest.mark.parametrize("verdict, status", [
    ({"approved": True}, "completed"), ({"approved": "true"}, "completed"),
    ({"approved": "false"}, "failed"), ({}, "failed"),
])
def test_workflow_manager_answer_is_read_explicitly(verdict, status, monkeypatch):
    from praisonaiagents import Workflow, llm

    reviewed = []

    class Manager:
        def __init__(self, model, verbose):
            self.model = model

        def get_response(self, *, prompt, system_prompt, output_json, verbose):
            assert not verbose  # the review is not printed
            reviewed.append(self.model)
            return json.dumps({**verdict, "reason": "checked"})

    monkeypatch.setattr(llm, "LLM", Manager)
    workflow = Workflow(
        steps=[lambda context: "draft"], process="hierarchical", manager_llm="gpt-4o-mini")
    assert workflow.run("go")["status"] == status
    assert reviewed == ["gpt-4o-mini"]


class _UnclearBackend:
    """Returns its own decision object, whose answer is text."""

    def __init__(self):
        self.asked = 0

    def request_approval_sync(self, request):
        self.asked += 1
        return SimpleNamespace(approved="false", scope="once", reason="not today")

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.mark.parametrize("is_async", [False, True])
def test_agent_asks_again_after_an_unclear_decision(is_async, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    runs = []

    def execute_command(command: str) -> str:
        """Run a command."""
        runs.append(command)
        return "ran"

    backend = _UnclearBackend()
    agent = Agent(name="ops", instructions="x", tools=[execute_command], approval=backend)
    for _ in range(2):
        if is_async:
            asyncio.run(agent.execute_tool_async("execute_command", {"command": "ls"}))
        else:
            agent.execute_tool("execute_command", {"command": "ls"})
    assert backend.asked == 2
    assert runs == []


def test_human_review_and_trace_need_an_explicit_approval(monkeypatch):
    from praisonaiagents import Agent, AgentTeam, Task
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.main import TaskOutput
    from praisonaiagents.trace import context_events

    recorded = []
    emitter = SimpleNamespace(approval_decided=lambda _id, approved, **kw: recorded.append(approved))
    context_events._approval_end(
        (emitter, SimpleNamespace(), None), SimpleNamespace(approved="false"))
    assert recorded == [False]

    monkeypatch.setattr(get_approval_registry(), "_global_backend", _UnclearBackend())
    writer = Agent(name="Writer", instructions="write")
    task = Task(name="draft", description="Draft", agent=writer, human_input=True)
    team = AgentTeam(agents=[writer], tasks=[task])
    output = TaskOutput(description="Draft", raw="text", agent="Writer")
    _, retry = team._apply_human_review(task, 0, output)
    assert retry is True
