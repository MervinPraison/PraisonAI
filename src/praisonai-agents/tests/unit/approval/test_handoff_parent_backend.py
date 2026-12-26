"""In a handoff, the approval backend of the agent that handed over answers for a target without one."""
import asyncio
import contextvars
import threading
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.handoff import Handoff, HandoffConfig, TypedHandoff, _handoff_sources_var
from praisonaiagents.approval import ApprovalDecision, get_approval_registry, require_approval
from praisonaiagents.approval.backends import AgentApproval
from praisonaiagents.approval.protocols import ApprovalConfig
from praisonaiagents.errors import HandoffTimeoutError
from praisonaiagents.model_harness import ScriptedModel
from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionMode, PermissionRule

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
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "store"))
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

    def read_file(filepath: str) -> str:
        """Read a file."""
        ran.append(filepath)
        return "text"

    agent = Agent(name=name, instructions="x", llm="gpt-4o-mini", output="silent",
                  tools=[write_file, execute_command, note, read_file], **kwargs)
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
@pytest.mark.parametrize("approval", [
    True, Backend(permission_mode=PermissionMode.BYPASS),
    ApprovalConfig(backend=Backend(), permission_mode=PermissionMode.BYPASS)])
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
@pytest.mark.parametrize("content", ["a", "later"])
def test_after_the_handoff_neither_the_parent_nor_its_answer_counts(content, fails, mode, console):
    child, backend = _calls(_agent("child"), fails=fails), Backend()
    parent = _agent("parent", approval=backend, handoffs=[child])

    async def hand_over_and_call():
        result = await parent.handoff_to_async(child, "do it")
        return result, await child.execute_tool_async(*_write(content))

    if mode == "sync":
        result, later = parent.handoff_to(child, "do it"), child.execute_tool(*_write(content))
    else:
        result, later = asyncio.run(hand_over_and_call())
    assert result.success is not fails
    assert later["approval_denied"] and child.ran == ["a"]
    assert len(backend.requests) == 1 and console.asked_by == ["child"]


def _uses(child, helper, how):
    """Replace the turn of *child* with a tool that runs *helper*, alone or in a team."""
    def ask_helper() -> str:
        """Ask a helper."""
        if how == "agent":
            return helper.chat("help")
        task = Task(description="help", expected_output="x", agent=helper)
        return str(AgentTeam(agents=[helper], tasks=[task], output="silent").start())

    child.tools.append(ask_helper)
    return _calls(child, ("ask_helper", {}))


@MODES
@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize("how", ["agent", "team", "agent that hands over"])
def test_the_parent_does_not_answer_for_an_agent_it_did_not_hand_to(how, own, mode, console):
    helper, backend = _calls(_agent("helper")), Backend()
    asks = "helper"
    if how == "agent that hands over":
        specialist, asks = _calls(_agent("specialist")), "specialist"
        helper = _hands_over(_agent("helper", handoffs=[specialist]), specialist)
    refuses = Backend(approved=False) if own else None
    child = _uses(_agent("child", approval=refuses), helper, "team" if how == "team" else "agent")
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert console.asked_by == [asks] and not backend.requests
    assert not helper.ran and not (refuses and refuses.requests)


def _read():
    return "read_file", {"filepath": "a.txt"}


class AllUses(Backend):
    """Answers "always allow all uses", which a backend with rules saves as one."""

    def request_approval_sync(self, request):
        decision = super().request_approval_sync(request)
        decision.metadata = {"persistent": True}
        return decision

    def get_permission_manager(self):
        rule = PermissionRule(pattern="read_file:*", action=PermissionAction.ALLOW, agent_name="child")
        return SimpleNamespace(get_rules=lambda agent_name: [rule])


class Scoped(Backend):
    def __init__(self, scope, **attributes):
        super().__init__(**attributes)
        self.scope = scope

    def request_approval_sync(self, request):
        decision = super().request_approval_sync(request)
        decision.scope = self.scope
        return decision


@MODES
@pytest.mark.parametrize("scope", ["once", "session", "always", "all uses"])
def test_an_answer_counts_only_where_the_same_agent_hands_over(scope, mode, monkeypatch):
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_required_tools", {*registry._required_tools, "read_file"})
    first = AllUses() if scope == "all uses" else Scoped(scope)
    child = _calls(_agent("child"), _read() if scope == "all uses" else None)
    parents = [_agent("one", approval=first), _agent("two", approval=Backend(approved=False))]

    async def in_one_context():
        for parent in (parents[0], parents[0], parents[1]):
            if mode == "sync":
                assert parent.handoff_to(child, "do it").success
            else:
                assert (await parent.handoff_to_async(child, "do it")).success

    asyncio.run(in_one_context())
    assert child.results[2]["approval_denied"] and len(child.ran) == 2
    assert parents[1]._approval_backend.asked_by == ["child"]
    # The first one gave its answer for later calls too; "once" holds where the context is the same.
    assert len(first.requests) == (2 if scope == "once" and mode == "sync" else 1)


@MODES
@pytest.mark.parametrize("given, asked", [("once", True), ("session", False), ("always", False), ("denied", True)])
def test_what_the_child_was_allowed_for_the_session_counts_in_a_handoff(given, asked, mode, console):
    """``once`` answers one call. The parent's approver refuses."""
    ran = []

    @require_approval(risk_level="high")
    def send_report(text: str) -> str:
        """Send a report."""
        ran.append(text)
        return "sent"

    own = Backend(approved=False) if given == "denied" else Scoped(given)
    get_approval_registry().set_backend(own, agent_name="child")
    child, backend = _agent("child"), Backend(approved=False)
    child.tools.append(send_report)
    _calls(child, ("send_report", {"text": "a"}))
    try:
        child.chat("do it")
        get_approval_registry().remove_backend("child")
        assert _handoff(mode, _agent("parent", approval=backend), child).success
    finally:
        get_approval_registry().remove_requirement("send_report")
    assert backend.asked_by == (["child"] if asked else []) and not console.requests
    assert len(ran) == (given != "denied") + (not asked)


@MODES
def test_an_always_answer_of_the_parent_is_not_saved_for_the_name_of_the_child(mode):
    """The store has no place for the parent, so it would count under any other agent after a restart."""
    child = _calls(_agent("child"))
    parent = _agent("parent", approval=Scoped("always"))
    for _ in range(2):
        assert _handoff(mode, parent, child).success
    assert child.ran == ["a"] * 2 and len(parent._approval_backend.requests) == 1
    assert not PermissionManager(agent_name="child").check("write:a.txt", "child").approved
    get_approval_registry().set_backend(Scoped("always"), agent_name="child")
    child.chat("do it")  # an answer to the child itself is saved
    assert PermissionManager(agent_name="child").check("write:a.txt", "child").approved


@MODES
def test_the_backend_is_told_that_a_rule_of_the_child_asks(mode):
    for permissions, told in (({"write:*": "ask"}, True), (None, None)):
        backend = Backend()
        child = _calls(_agent("child", approval=ApprovalConfig(permissions=permissions) if permissions else None))
        assert _handoff(mode, _agent("parent", approval=backend), child).success
        assert backend.requests[0].context.get("ask_rule") is told


@MODES
def test_all_uses_allowed_to_the_child_itself_count_in_a_handoff(mode):
    child = _calls(_agent("child", approval=ApprovalConfig(permissions={"read:*": "allow"})),
                   ("read_file", {"filepath": ".env"}))
    get_approval_registry().set_backend(AllUses(), agent_name="child")
    child.chat("do it")
    get_approval_registry().remove_backend("child")
    backend = Backend(approved=False)
    assert _handoff(mode, _agent("parent", approval=backend), child).success
    assert child.ran == [".env"] * 2 and not backend.requests


@MODES
@pytest.mark.parametrize("scope", ["session", "always"])
@pytest.mark.parametrize("second_rule", [None, {"write:*": "ask"}])
def test_what_one_parent_allows_by_its_rule_does_not_count_for_another(second_rule, scope, mode, console):
    first, second = Scoped(scope), Backend(approved=False)
    parents = [_agent("one", approval=ApprovalConfig(backend=first, permissions={"write:*": "ask"})),
               _agent("two", approval=ApprovalConfig(backend=second, permissions=second_rule))]
    ran = parents[0].ran  # the child has the same tools, so the rule of the first one holds for it
    child = Agent(name="child", instructions="x", output="silent", tools=parents[0].tools,
                  llm=ScriptedModel([ScriptedModel.tool_call(*_write()), "done"] * 4))
    parents[1].tools = parents[0].tools
    for parent in (parents[0], parents[0], parents[1]):
        assert _handoff(mode, parent, child).success
    child.chat("x")  # nor for the child on its own
    assert ran == ["a"] * 2 and first.asked_by == second.asked_by == console.asked_by == ["child"]


@MODES
def test_all_uses_allowed_by_the_parent_covers_secret_files_too(mode):
    child = _calls(_agent("child", approval=ApprovalConfig(permissions={"read:*": "allow"})),
                   ("read_file", {"filepath": ".env"}))
    first, second = AllUses(), Backend(approved=False)
    parents = [_agent("one", approval=first), _agent("two", approval=second)]
    for parent in (parents[0], parents[0], parents[1]):
        assert _handoff(mode, parent, child).success
    assert child.ran == [".env"] * 2 and len(first.requests) == len(second.requests) == 1


@MODES
def test_a_tool_that_asks_itself_finds_the_answer_of_the_parent(mode, console):
    ran = []

    @require_approval(risk_level="high")
    def send_report(text: str) -> str:
        """Send a report."""
        ran.append(text)
        return "sent"

    child, backend = _agent("child"), Backend()
    child.tools.append(send_report)
    _calls(child, ("send_report", {"text": "a"}))
    try:
        assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    finally:
        get_approval_registry().remove_requirement("send_report")
    assert ran == ["a"] and backend.asked_by == ["child"] and not console.requests


@MODES
@pytest.mark.parametrize("by_parent", [True, False])
def test_background_work_does_not_keep_the_answer_of_the_parent(mode, by_parent):
    from praisonaiagents.agent.tool_execution import leave_turn
    counts, registry = [], get_approval_registry()

    @require_approval(risk_level="high")
    def send_report(text: str) -> str:
        """Send a report."""
        def in_background():
            counts.append(registry.is_already_approved("send_report", {"text": text}))
            leave_turn()
            counts.append(registry.is_already_approved("send_report", {"text": text}))
        contextvars.copy_context().run(in_background)
        return "sent"

    child, backend = _agent("child", **({} if by_parent else {"approval": Backend()})), Backend()
    child.tools.append(send_report)
    _calls(child, ("send_report", {"text": "a"}))
    try:
        assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    finally:
        registry.remove_requirement("send_report")
    assert counts == [True, not by_parent]  # as on main, its own answer goes on


@MODES
def test_what_a_skill_allows_the_child_is_not_asked(mode):
    child, backend, ran = _agent("child"), Backend(approved=False), []

    def schedule_pause(name: str) -> str:
        """Pause a job."""
        ran.append(name)
        return "paused"

    child.tools.append(schedule_pause)
    _calls(child, ("schedule_pause", {"name": "a"}))
    get_approval_registry().auto_approve_tool("schedule_pause", child._approval_scope_id)
    assert _handoff(mode, _agent("parent", approval=backend, handoffs=[child]), child).success
    assert ran == ["a"] and not backend.requests


@pytest.mark.parametrize("from_finalizer", [False, True])
@pytest.mark.parametrize("closed", ["parent", "child"])
def test_the_answers_of_a_handoff_go_with_either_agent(closed, from_finalizer):
    registry = get_approval_registry()
    child, other = _calls(_agent("child")), _calls(_agent("other"))
    parent = _agent("parent", approval=Scoped("session"))
    keeps = _agent("keeps", approval=Scoped("session"))

    async def run():
        await parent.handoff_to_async(child, "do it")
        await keeps.handoff_to_async(other, "do it")
        gone = parent if closed == "parent" else child
        registry.release_scope(gone._approval_scope_id, from_finalizer=from_finalizer)
        if from_finalizer:  # the cache is cleaned at the next write
            registry.mark_approved("note", {}, "someone")
        return {scope for scope, _ in registry._approved_context.get().values()} - {"someone"}

    kept = {(other._approval_scope_id, keeps._approval_scope_id)}
    assert asyncio.run(run()) == kept
    assert {scope for scope, _ in registry._session_scoped_targets} == kept


@pytest.mark.parametrize("closed", ["parent", "child"])
def test_all_uses_allowed_in_a_handoff_go_with_either_agent(closed, monkeypatch):
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_required_tools", {*registry._required_tools, "read_file"})
    child = _calls(_agent("child"), ("read_file", {"filepath": "a.txt"}))
    parent = _agent("parent", approval=AllUses())
    scope = (child._approval_scope_id, parent._approval_scope_id)
    assert parent.handoff_to(child, "do it").success and registry.allows_all_uses("read_file", scope)
    (parent if closed == "parent" else child).close()
    assert not registry.allows_all_uses("read_file", scope)


@MODES
@pytest.mark.parametrize("when", ["before the answer", "after the answer"])
@pytest.mark.parametrize("scope", ["once", "session", "all uses"])
def test_after_the_parent_is_closed_its_answer_covers_no_later_call(scope, when, mode, monkeypatch):
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_required_tools", {*registry._required_tools, "read_file"})
    backend = AllUses() if scope == "all uses" else Scoped(scope)
    child, parent = _agent("child"), _agent("parent", approval=backend)
    call = _read() if scope == "all uses" else _write()
    answer = backend.request_approval_sync

    def answers(request):
        if when == "before the answer" and not backend.requests:
            parent.close()
        return answer(request)

    backend.request_approval_sync = answers

    def chat(prompt, tools=None, **kwargs):
        child.execute_tool(*call)
        contextvars.copy_context().run(parent.close)  # as from another thread
        child.execute_tool(*call)
        return "done"

    async def achat(prompt, tools=None, **kwargs):
        await child.execute_tool_async(*call)
        await asyncio.create_task(parent.aclose())
        await child.execute_tool_async(*call)
        return "done"

    child.chat, child.achat = chat, achat
    assert _handoff(mode, parent, child).success
    assert len(backend.requests) == len(child.ran) == 2
    assert not registry._session_scoped_targets


@MODES
def test_a_nearer_agent_whose_backend_is_set_by_name_answers(mode, console):
    grandchild = _calls(_agent("grandchild"))
    child = _hands_over(_agent("child", handoffs=[grandchild]), grandchild)
    parent, named = _agent("parent", approval=Backend(), handoffs=[child]), Backend()
    get_approval_registry().set_backend(named, agent_name="child")
    assert _handoff(mode, parent, child).success
    assert named.asked_by == ["grandchild"] and grandchild.ran == ["a"]
    assert not parent._approval_backend.requests and not console.requests


@MODES
@pytest.mark.parametrize("as_approver", [True, False])
def test_an_approver_that_hands_over_is_not_asked_for_its_target(as_approver, mode, console):
    """It waits for that target, so it could not answer before the time limit."""
    specialist, turns = _calls(_agent("specialist")), []
    reviewer = _agent("reviewer", handoffs=[specialist])

    async def achat(prompt, tools=None, **kwargs):
        turns.append(prompt)
        assert len(turns) == 1, "asked while it waits"
        await reviewer.handoff_to_async(specialist, "look at it")
        return "APPROVE"

    reviewer.achat, reviewer.chat = achat, lambda prompt, tools=None, **kwargs: asyncio.run(achat(prompt))
    target = _calls(_agent("child")) if as_approver else reviewer
    parent = _agent("parent", approval=AgentApproval(approver_agent=reviewer), handoffs=[target])
    assert _handoff(mode, parent, target).success
    assert console.asked_by == ["specialist"] and not specialist.ran and len(turns) == 1
    assert not as_approver or target.ran == ["a"]


@pytest.mark.parametrize("who", ["child", "helper"])
def test_background_work_that_outlives_the_handoff_does_not_ask_the_parent(who, console):
    from praisonaiagents.background.runner import BackgroundRunner

    child, backend, jobs = _agent("child"), Backend(), []
    worker = child if who == "child" else _agent("helper")
    parent = _agent("parent", approval=backend, handoffs=[child])

    async def work():
        return await worker.execute_tool_async(*_write())

    async def achat(prompt, tools=None, **kwargs):
        jobs.append(await BackgroundRunner().submit(work))
        return "started"

    async def run():
        assert (await parent.handoff_to_async(child, "do it")).success
        return await asyncio.wait_for(jobs[0]._future, 30)

    child.achat = achat
    assert asyncio.run(run())["approval_denied"]
    assert console.asked_by == [who] and not backend.requests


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


@MODES
def test_an_approval_after_the_time_limit_of_the_handoff_runs_nothing(mode):
    answer, answered = threading.Event(), threading.Event()

    class Slow(Scoped):
        def request_approval_sync(self, request):
            assert answer.wait(30)
            answered.set()
            return super().request_approval_sync(request)

        async def request_approval(self, request):
            return await asyncio.to_thread(self.request_approval_sync, request)

    parent, config = _agent("parent", approval=Slow("session")), HandoffConfig(timeout_seconds=1)
    child = Agent(name="child", instructions="x", output="silent", tools=parent.tools,
                  llm=ScriptedModel([ScriptedModel.tool_call(*_write()), "done"]))
    before = set(threading.enumerate())

    async def hand_over():
        try:
            await parent.handoff_to_async(child, "do it", config=config)
        finally:
            answer.set()  # before the loop closes, which waits for the approver's thread

    with pytest.raises(HandoffTimeoutError):
        parent.handoff_to(child, "do it", config=config) if mode == "sync" else asyncio.run(hand_over())
    answer.set()
    assert answered.wait(30)
    for thread in set(threading.enumerate()) - before:
        if thread.name.startswith(("handoff-", "tool-")):
            thread.join(2)  # the turn that got the late answer; an idle worker of a pool stays
    assert not parent.ran and not get_approval_registry()._session_scoped_targets


@pytest.mark.parametrize("scope", ["session", "all_uses"])
def test_an_unrelated_agent_closed_while_an_answer_is_kept_blocks_nothing(monkeypatch, scope):
    """The garbage collector may close one at any moment, also while the registry holds its lock."""
    registry = get_approval_registry()
    lock = registry._scope_lock

    class Lock:
        """The collector runs right after the lock is taken."""
        acquire, release = lock.acquire, lock.release

        def __enter__(self):
            assert lock.acquire(timeout=5), "waits for itself"
            registry._dead_scope_ids.append("someone:else")

        def __exit__(self, *_):
            lock.release()

    monkeypatch.setattr(registry, "_scope_lock", Lock())
    monkeypatch.setattr(registry, "_session_scoped_targets", set())
    monkeypatch.setattr("praisonaiagents.approval.registry._answered_all_uses", lambda *_: scope == "all_uses")
    decision = ApprovalDecision(approved=True, scope="session")

    registry._persist_scoped_decision(
        "child", "write_file", {"filepath": "a"}, decision, scope_id=("child:1", "parent:1"), backend=None)

    assert registry._session_scoped_targets
