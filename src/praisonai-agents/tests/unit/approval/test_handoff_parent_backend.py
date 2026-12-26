"""In a handoff, the approval backend of the agent that handed over answers for a target without one."""
import asyncio

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent
from praisonaiagents.agent.handoff import Handoff, TypedHandoff, _handoff_sources_var
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.approval.backends import AgentApproval
from praisonaiagents.approval.protocols import ApprovalConfig
from praisonaiagents.permissions import PermissionMode

MODES = pytest.mark.parametrize("mode", ["sync", "async"])


class Backend:
    def __init__(self, approved=True, **attributes):
        self.approved, self.requests = approved, []
        self.__dict__.update(attributes)

    def request_approval_sync(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason="answered")

    async def request_approval(self, request):
        return self.request_approval_sync(request)

    @property
    def asked_by(self):
        return [request.agent_name for request in self.requests]


@pytest.fixture(autouse=True)
def console(tmp_path, monkeypatch):
    """The answer where nobody was configured: a refusal instead of the server console."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.delenv("PRAISONAI_TOOL_SAFETY", raising=False)
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    registry, refuses = get_approval_registry(), Backend(approved=False)
    monkeypatch.setattr(registry, "_agent_backends", {})
    monkeypatch.setattr(registry, "_global_backend", None)
    monkeypatch.setattr(
        registry, "get_backend", lambda agent_name=None: registry._configured_backend(agent_name) or refuses)
    registry.clear_approved()
    yield refuses
    registry.clear_approved()


def _agent(name, **kwargs):
    """An agent with local tools; ``agent.ran`` lists what they did."""
    ran = []

    def write_file(filepath: str, content: str) -> str:
        """Write a file."""
        ran.append(content)
        return "wrote"

    def execute_command(command: str) -> str:
        """Run a command."""
        ran.append(command)
        return "executed"

    def note(text: str) -> str:
        """Keep a note."""
        ran.append(text)
        return "noted"

    agent = Agent(name=name, instructions="x", llm="gpt-4o-mini", output="silent",
                  tools=[write_file, execute_command, note], **kwargs)
    agent.ran, agent.results = ran, []
    return agent


def _write(content="a"):
    return "write_file", {"filepath": "a.txt", "content": content}


def _calls(agent, call=None, fails=False):
    """Replace the turn of *agent* with one tool call."""
    call = call or _write()

    def end():
        if fails:
            raise RuntimeError("the turn failed")
        return "done"

    def chat(prompt, tools=None, **kwargs):
        agent.results.append(agent.execute_tool(*call))
        return end()

    async def achat(prompt, tools=None, **kwargs):
        agent.results.append(await agent.execute_tool_async(*call))
        return end()

    agent.chat, agent.achat = chat, achat
    return agent


def _hands_over(agent, target):
    """Replace the turn of *agent* with a handoff to *target*."""
    def chat(prompt, tools=None, **kwargs):
        return agent.handoff_to(target, "do it").response

    async def achat(prompt, tools=None, **kwargs):
        return (await agent.handoff_to_async(target, "do it")).response

    agent.chat, agent.achat = chat, achat
    return agent


def _handoff(mode, source, target):
    if mode == "sync":
        return source.handoff_to(target, "do it")
    return asyncio.run(source.handoff_to_async(target, "do it"))


@MODES
@pytest.mark.parametrize("approved", [True, False])
def test_the_parent_is_asked_once_for_its_child(approved, mode, console):
    child, backend = _calls(_agent("child")), Backend(approved)
    parent = _agent("parent", approval=backend, handoffs=[child])
    assert _handoff(mode, parent, child).success
    assert backend.asked_by == ["child"] and backend.requests[0].tool_name == "write_file"
    assert child.ran == (["a"] if approved else [])
    assert approved or child.results[0]["approval_denied"]
    assert not console.requests


class Payload(BaseModel):
    order: int


@pytest.mark.parametrize("path", ["tool", "typed", "typed async"])
def test_the_other_ways_to_hand_over_ask_the_parent_too(path, console):
    child, backend = _calls(_agent("child")), Backend()
    parent = _agent("parent", approval=backend)
    if path == "tool":
        Handoff(agent=child).to_tool_function(parent)(task="do it")
    elif path == "typed":
        TypedHandoff(agent=child, input_schema=Payload).execute_programmatic(parent, Payload(order=1))
    else:
        async def hand_over():
            await TypedHandoff(agent=child, input_schema=Payload).execute_async(parent, Payload(order=1))
            return _handoff_sources_var.get()

        assert asyncio.run(hand_over()) == ()
    assert backend.asked_by == ["child"] and child.ran == ["a"]
    assert not console.requests and _handoff_sources_var.get() == ()


@MODES
@pytest.mark.parametrize("middle, asked", [
    (lambda: Backend(), "middle"), (lambda: None, "parent"), (lambda: True, "parent"),
    (lambda: Backend(attached_by_default=True), "parent")])
def test_the_nearest_configured_backend_answers(middle, asked, mode, console):
    grandchild = _calls(_agent("grandchild"))
    child = _hands_over(_agent("child", approval=middle(), handoffs=[grandchild]), grandchild)
    parent = _agent("parent", approval=Backend(), handoffs=[child])
    assert _handoff(mode, parent, child).success
    agent, other = (child, parent) if asked == "middle" else (parent, child)
    assert agent._approval_backend.asked_by == ["grandchild"] and grandchild.ran == ["a"]
    assert not getattr(other._approval_backend, "requests", None) and not console.requests


@MODES
@pytest.mark.parametrize("where", ["agent", "registry", "registry for all"])
def test_a_backend_for_the_child_answers_itself(where, mode):
    own, backend = Backend(), Backend()
    child = _calls(_agent("child", approval=own if where == "agent" else None))
    if where != "agent":
        get_approval_registry().set_backend(own, agent_name="child" if where == "registry" else None)
    parent = _agent("parent", approval=backend, handoffs=[child])
    assert _handoff(mode, parent, child).success
    assert own.asked_by == ["child"] and not backend.requests


@MODES
def test_the_parent_replaces_a_console_that_was_attached_by_default(mode):
    attached, backend = Backend(attached_by_default=True), Backend()
    child = _calls(_agent("child", approval=attached))
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert backend.asked_by == ["child"] and not attached.requests


@MODES
@pytest.mark.parametrize("approval", [True, Backend(permission_mode=PermissionMode.BYPASS)])
def test_a_parent_that_approves_everything_does_not_answer(approval, mode, console):
    child = _calls(_agent("child"))
    assert _handoff(mode, _agent("parent", approval=approval, handoffs=[child]), child).success
    assert child.results[0]["approval_denied"] and not child.ran
    assert console.asked_by == ["child"]


@MODES
def test_an_approver_does_not_answer_for_itself(mode, console):
    child = _calls(_agent("child"))
    parent = _agent("parent", approval=AgentApproval(approver_agent=child), handoffs=[child])
    assert _handoff(mode, parent, child).success
    assert console.asked_by == ["child"] and not child.ran


@MODES
def test_a_tool_denied_to_the_child_stays_denied(mode):
    child, backend = _calls(_agent("child"), ("execute_command", {"command": "ls"})), Backend()
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert child.results[0]["permission_denied"] and not child.ran and not backend.requests


@MODES
def test_a_tool_that_runs_unasked_gets_no_prompt(mode):
    child = _calls(_agent("child", approval=ApprovalConfig(all_tools=True)), ("note", {"text": "a"}))
    backend = Backend(approved=False)
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert child.ran == ["a"] and not backend.requests


@MODES
@pytest.mark.parametrize("fails", [False, True])
def test_after_the_handoff_the_parent_is_not_asked(fails, mode, console):
    child, backend = _calls(_agent("child"), fails=fails), Backend()
    parent = _agent("parent", approval=backend, handoffs=[child])

    async def hand_over_and_call():
        result = await parent.handoff_to_async(child, "do it")
        return result, await child.execute_tool_async(*_write("later"))

    if mode == "sync":
        result, later = parent.handoff_to(child, "do it"), child.execute_tool(*_write("later"))
    else:
        result, later = asyncio.run(hand_over_and_call())
    assert result.success is not fails
    assert later["approval_denied"] and child.ran == ["a"]
    assert len(backend.requests) == 1 and console.asked_by == ["child"]


def test_background_work_that_outlives_the_handoff_does_not_ask_the_parent(console):
    from praisonaiagents.background.runner import BackgroundRunner

    child, helper, backend, jobs = _agent("child"), _agent("helper"), Backend(), []
    parent = _agent("parent", approval=backend, handoffs=[child])

    async def work():
        return await helper.execute_tool_async(*_write())

    async def achat(prompt, tools=None, **kwargs):
        jobs.append(await BackgroundRunner().submit(work))
        return "started"

    async def run():
        assert (await parent.handoff_to_async(child, "do it")).success
        return await asyncio.wait_for(jobs[0]._future, 30)

    child.achat = achat
    assert asyncio.run(run())["approval_denied"]
    assert console.asked_by == ["helper"] and not backend.requests


@MODES
def test_auto_approve_of_the_environment_still_answers_first(mode, monkeypatch):
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    child = _calls(_agent("child", approval="full"), ("execute_command", {"command": "ls"}))
    backend = Backend(approved=False, implied_by_rules=True)
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert child.ran == ["ls"] and not backend.requests


def test_handoffs_at_the_same_time_ask_their_own_parent(console):
    backends, children = [Backend(), Backend()], [_agent("child-0"), _agent("child-1")]
    parents = [_agent(f"parent-{i}", approval=backends[i], handoffs=[children[i]]) for i in range(2)]

    async def run():
        inside = [asyncio.Event(), asyncio.Event()]

        def turn(i):
            async def achat(prompt, tools=None, **kwargs):
                inside[i].set()
                await inside[1 - i].wait()  # both handoffs are open now
                children[i].results.append(await children[i].execute_tool_async(*_write(str(i))))
                return "done"
            return achat

        for i in range(2):
            children[i].achat = turn(i)
        return await asyncio.wait_for(
            asyncio.gather(*(parents[i].handoff_to_async(children[i], "do it") for i in range(2))), 30)

    assert all(result.success for result in asyncio.run(run()))
    assert [backend.asked_by for backend in backends] == [["child-0"], ["child-1"]]
    assert [child.ran for child in children] == [["0"], ["1"]] and not console.requests
