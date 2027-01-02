"""A tool names the actions that ask for approval first (``approval_actions``)."""
import asyncio
import functools
from types import MappingProxyType, MethodType, SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision
from praisonaiagents.approval.backends import AutoApproveBackend
from praisonaiagents.approval.utils import action_approval_risk
from praisonaiagents.permissions import PermissionMode
from praisonaiagents.permissions.manager import set_user_permissions
from praisonaiagents.tools import tool
from praisonaiagents.tools.base import BaseTool


class MailTool(BaseTool):
    name = "mail"
    description = "Read and send mail."
    approval_actions = {
        "send": "high", "Archive": "medium", "mark-read": "low", "wipe": "critical", "odd": "urgent",
        "list": None, "send_mail": "high", "list_mail": None,
    }

    def __init__(self):
        self.ran = []
        super().__init__()

    def run(self, action: str = "list", **kwargs):
        self.ran.append(action)
        return f"did {action}"

    def send_mail(self, to: str):
        return self.run("send", to=to)

    def list_mail(self, folder: str = "inbox"):
        return self.run("list")


class NoDefaultTool(MailTool):
    def run(self, action: str, **kwargs):
        return super().run(action)


class SendByDefaultTool(MailTool):
    def run(self, action: str = "send", **kwargs):
        return super().run(action)


class Backend:
    def __init__(self, approved=False):
        self.approved, self.requests = approved, []

    def request_approval_sync(self, request):
        self.requests.append(request)
        return ApprovalDecision(approved=self.approved, reason="answered")

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.fixture(autouse=True)
def _own_state(monkeypatch, tmp_path):
    from praisonaiagents.tools import registry
    monkeypatch.setattr(registry, "_global_registry", registry.ToolRegistry())
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)


def _agent(tools, backend, **kwargs):
    agent = Agent(name="mailer", instructions="x", llm="gpt-4o-mini", tools=tools, **kwargs)
    agent._approval_backend = backend
    return agent


@pytest.mark.parametrize("arguments, risk", [
    ({"action": "send"}, "high"),
    ({"action": " SEND "}, "high"),
    ({"Action=": "send"}, "high"),
    ({"action": "archive"}, "medium"),
    ({"action": "Mark_Read"}, "low"),
    ({"action": "wipe"}, "critical"),
    ({"action": "odd"}, "high"),        # not a risk level
    ({"action": "forward"}, "high"),    # not listed
    ({"action": ["list"]}, "high"),
    ({"action": None}, "high"),
    ({"action": "LIST"}, None),
    ({}, None),                         # runs the default, ``list``
    ({"action": "list", "Action": "send"}, "high"),
])
def test_risk_of_a_call(arguments, risk):
    assert action_approval_risk(MailTool(), arguments) == risk


def test_a_missing_action_is_the_default_of_run_or_asks():
    assert action_approval_risk(SendByDefaultTool(), {}) == "high"
    assert action_approval_risk(NoDefaultTool(), {}) == "high"


def test_a_tool_without_the_declaration_never_asks():
    class Plain(MailTool):
        approval_actions = None

    assert action_approval_risk(Plain(), {"action": "send"}) is None
    assert action_approval_risk(lambda action: action, {"action": "send"}) is None


@pytest.mark.parametrize("names", [["send"], "send", MappingProxyType({"send": "high"})])
def test_other_forms_of_the_declaration_ask_too(names):
    class Names(MailTool):
        approval_actions = names

    assert action_approval_risk(Names(), {"action": "send"}) == "high"
    assert action_approval_risk(Names(), {"action": "list"}) == "high"


def _wrapped(mail):
    @functools.wraps(mail.run)
    def logged(*args, **kwargs):
        return mail.run(*args, **kwargs)
    return logged


@pytest.mark.parametrize("wrap", [
    lambda mail: type(mail),
    lambda mail: mail.run,
    lambda mail: functools.partial(mail.run, folder="inbox"),
    lambda mail: tool(mail.run),
    lambda mail: tool(name="post")(mail.run),
    _wrapped,
    lambda mail: tool(_wrapped(mail)),
])
def test_a_wrapped_or_bound_tool_asks_the_same(wrap):
    wrapped = wrap(MailTool())
    assert action_approval_risk(wrapped, {"action": "send"}) == "high"
    assert action_approval_risk(wrapped, {"action": "list"}) is None
    assert action_approval_risk(wrapped, {}) is None


def test_an_action_bound_in_advance_counts():
    mail = MailTool()
    for bound in (functools.partial(mail.run, "send"), functools.partial(mail.run, action="send")):
        assert action_approval_risk(bound, {}) == "high"
    assert action_approval_risk(functools.partial(mail.run, "send"), {"action": "list"}) == "high"
    assert action_approval_risk(functools.partial(mail.run, "list"), {}) is None


def test_a_method_for_one_action_is_judged_by_its_name():
    mail = MailTool()
    assert action_approval_risk(mail.send_mail, {"to": "a"}) == "high"
    assert action_approval_risk(mail.send_mail, {"to": "a", "action": "list"}) == "high"
    assert action_approval_risk(tool(mail.send_mail), {"to": "a"}) == "high"
    assert action_approval_risk(mail.list_mail, {}) is None


def _logged(function):
    @functools.wraps(function)
    def logged(*args, **kwargs):
        return function(*args, **kwargs)
    return logged


class _Logged:
    """The same decorator, written as a class."""

    def __init__(self, function):
        functools.update_wrapper(self, function)
        self.func = function

    def __call__(self, *args, **kwargs):
        return self.func(*args, **kwargs)

    def __get__(self, owner, kind=None):
        return self if owner is None else MethodType(self, owner)


class DecoratedMailTool(MailTool):
    run = _logged(MailTool.run)
    send_mail = _logged(MailTool.send_mail)
    list_mail = _logged(_logged(MailTool.list_mail))
    forward = _Logged(MailTool.send_mail)
    archive = classmethod(_logged(lambda cls, to="a": "archived"))
    send_note = functools.partialmethod(MailTool.send_mail, to="a")


def test_a_decorated_method_asks_the_same():
    mail = DecoratedMailTool()
    assert action_approval_risk(mail.run, {"action": "archive"}) == "medium"
    assert action_approval_risk(mail.run, {}) is None
    assert action_approval_risk(mail.send_mail, {"to": "a"}) == "high"
    assert action_approval_risk(mail.list_mail, {}) is None
    assert action_approval_risk(mail.forward, {"to": "a"}) == "high"
    assert action_approval_risk(mail.archive, {}) == "high"
    for wrap in (functools.partial, tool, _logged):
        assert action_approval_risk(wrap(mail.send_mail), {"to": "a"}) == "high"
        assert action_approval_risk(wrap(mail.list_mail), {}) is None


@pytest.mark.parametrize("mail", [MailTool(), DecoratedMailTool()])
def test_a_partial_of_the_class_and_its_tool_is_the_method(mail):
    kind = type(mail)
    assert action_approval_risk(functools.partial(kind.send_mail, mail), {"to": "a"}) == "high"
    assert action_approval_risk(functools.partial(kind.send_mail, self=mail), {"to": "a"}) == "high"
    assert action_approval_risk(functools.partial(kind.list_mail, mail), {}) is None
    assert action_approval_risk(functools.partial(kind.run, mail, "send"), {}) == "high"
    assert action_approval_risk(functools.partial(kind.run, mail), {"action": "list"}) is None


def test_a_partial_of_a_parent_method_is_that_method():
    class Sub(MailTool):
        forward = _logged(MailTool.send_mail)

        def send_mail(self, to):
            return super().send_mail(to)

    class Renamed(MailTool):
        def _send(self, to):
            return to

        _send.__name__ = "send_mail"
        deliver = _send

    assert action_approval_risk(functools.partial(MailTool.send_mail, Sub()), {"to": "a"}) == "high"
    assert action_approval_risk(functools.partial(MailTool.list_mail, Sub()), {}) is None
    assert action_approval_risk(functools.partial(Sub.forward, Sub()), {"to": "a"}) == "high"
    assert action_approval_risk(functools.partial(Renamed.deliver, Renamed()), {"to": "a"}) == "high"
    assert action_approval_risk(functools.partial(object.__repr__), {}) is None


def test_a_method_without_a_name_asks():
    mail = MailTool()
    assert action_approval_risk(MethodType(functools.partial(MailTool.send_mail), mail), {"to": "a"}) == "high"


def test_a_method_asks_its_own_tool_first():
    class OtherTool(MailTool):
        approval_actions = {"list_mail": "low"}
        list_mail = functools.wraps(MailTool().list_mail)(lambda self: "listed")

    assert action_approval_risk(OtherTool().list_mail, {}) == "low"


def test_many_decorators_keep_the_level():
    send = MailTool().send_mail
    for _ in range(10):
        send = _logged(send)
    assert action_approval_risk(send, {"to": "a"}) == "high"


def test_a_partialmethod_is_the_method_it_calls():
    mail = DecoratedMailTool()
    assert action_approval_risk(mail.send_note, {}) == "high"
    assert action_approval_risk(_logged(mail.send_note), {}) == "high"


def test_a_method_that_stands_for_the_method_of_a_tool_asks():
    class Box:
        send = functools.wraps(MailTool().send_mail)(lambda self, to: to)

    assert action_approval_risk(Box().send, {"to": "a"}) == "high"


def test_a_tool_that_wraps_itself_ends():
    def note(text):
        return text

    note.__wrapped__ = note
    assert action_approval_risk(note, {"action": "send"}) is None


def _call(agent, mode, name, arguments):
    if mode == "sync":
        return agent.execute_tool(name, arguments)
    return asyncio.run(agent.execute_tool_async(name, arguments))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_only_the_listed_action_asks(mode):
    mail, backend = MailTool(), Backend()
    agent = _agent([mail], backend)
    assert "did list" in str(_call(agent, mode, "mail", {"action": "list"}))
    assert not backend.requests
    result = _call(agent, mode, "mail", {"action": "Send", "to": "a"})
    assert result["approval_denied"] and mail.ran == ["list"]
    assert [r.risk_level for r in backend.requests] == ["high"]
    backend.approved = True
    assert "did send" in str(_call(agent, mode, "mail", {"action": "send", "to": "a"}))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_a_decorated_method_given_alone_asks(mode):
    mail, backend = DecoratedMailTool(), Backend()
    agent = _agent([mail.send_mail, mail.list_mail], backend)
    assert "did list" in str(_call(agent, mode, "list_mail", {}))
    assert not backend.requests
    assert _call(agent, mode, "send_mail", {"to": "a"})["approval_denied"] and mail.ran == ["list"]
    assert [r.risk_level for r in backend.requests] == ["high"]
    backend.approved = True
    assert "did send" in str(_call(agent, mode, "send_mail", {"to": "a"}))


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_the_registry_backend_is_asked_when_the_agent_has_none(mode):
    from praisonaiagents.approval import get_approval_registry
    backend = Backend()
    agent = _agent([MailTool()], None)
    get_approval_registry().set_backend(backend, agent_name="mailer")
    try:
        assert "did list" in str(_call(agent, mode, "mail", {}))
        assert _call(agent, mode, "mail", {"action": "archive"})["approval_denied"]
    finally:
        get_approval_registry().remove_backend("mailer")
    assert [r.risk_level for r in backend.requests] == ["medium"]


def test_tools_of_one_async_call_ask_too():
    mail, backend = MailTool(), Backend()
    agent = _agent([], backend)
    result = asyncio.run(agent.execute_tool_async("mail", {"action": "send"}, tools_override=[mail]))
    assert result["approval_denied"] and not mail.ran


def test_an_agent_that_approves_runs_it_unasked():
    mail = MailTool()
    agent = Agent(name="mailer", instructions="x", llm="gpt-4o-mini", tools=[mail], approval=True)
    assert "did send" in str(agent.execute_tool("mail", {"action": "send"}))


def test_an_allow_rule_of_the_user_answers(monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.user_rules._approve", True)
    mail = MailTool()
    previous = set_user_permissions({"mail": "allow"})
    try:
        agent = Agent(name="mailer", instructions="x", llm="gpt-4o-mini", tools=[mail])
        agent._approval_backend = None
        assert "did send" in str(agent.execute_tool("mail", {"action": "send"}))
    finally:
        set_user_permissions(previous)


def test_a_call_from_code_asks_too(monkeypatch):
    from praisonaiagents.tools import python_tools, tool_proxy
    mail, backend, seen = MailTool(), Backend(), {}
    agent = _agent([mail], backend)
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent._attach_code_execution_tools(
        "unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["mail"]))

    def call(*args, **kwargs):
        return tool_proxy._invoke_with_approval("mail", mail, args, kwargs, policy_hook=seen["policy_hook"])

    assert call(action="list") == "did list" and not backend.requests
    with pytest.raises(PermissionError):
        call(action="send", to="a")
    backend.approved = True
    assert call(action="send") == "did send" and len(backend.requests) == 2


@pytest.mark.parametrize("permission_mode", [PermissionMode.PLAN, PermissionMode.DONT_ASK])
def test_modes_that_never_ask_refuse_the_action(permission_mode):
    mail, backend = MailTool(), Backend(approved=True)
    agent = _agent([mail], backend)
    agent._permission_mode = permission_mode
    assert "did list" in str(agent.execute_tool("mail", {"action": "list"}))
    assert agent.execute_tool("mail", {"action": "send"})["approval_denied"]
    assert mail.ran == ["list"] and not backend.requests


def test_a_class_asks_for_the_method_that_runs():
    class Mail:
        approval_actions = {"list": None, "send": "high"}

        def run(self, action="list"):
            return action

        def _run(self, action="send"):
            return action

    assert action_approval_risk(Mail, {}) == "high"
    assert action_approval_risk(Mail(), {}) is None


def test_the_action_that_runs_is_the_one_that_is_checked():
    from praisonaiagents.tools.tool_proxy import _bind_kwargs

    def mail(action, /, **kwargs):
        return action

    assert _bind_kwargs(mail, ("send",), {"action": "list", "to": "a"}) == {"action": "send", "to": "a"}


def test_a_backend_in_plan_mode_refuses_the_action():
    mail, backend = MailTool(), Backend(approved=True)
    backend.permission_mode = PermissionMode.PLAN
    agent = _agent([mail], backend)
    assert "did list" in str(agent.execute_tool("mail", {"action": "list"}))
    assert agent.execute_tool("mail", {"action": "send"})["approval_denied"]
    assert mail.ran == ["list"] and not backend.requests
    backend.permission_mode = PermissionMode.DEFAULT
    assert "did send" in str(agent.execute_tool("mail", {"action": "send"}))


def test_a_backend_in_plan_mode_is_asked_about_a_tool_that_reads_a_skill():
    def read_skill_file(path: str) -> str:
        """Read."""
        return "text of the skill"

    backend = Backend(approved=True)
    backend.permission_mode = PermissionMode.PLAN
    agent = _agent([read_skill_file], backend)
    assert "text of the skill" in str(agent.execute_tool("read_skill_file", {"path": "a.md"}))
    assert not agent._backend_plan_refuses("read_skill_file")


@pytest.mark.parametrize("call_mode", ["sync", "async"])
@pytest.mark.parametrize("source_mode", ["plan", "dont_ask", "plan backend"])
def test_a_mode_that_never_asks_holds_for_the_action_after_a_handoff(source_mode, call_mode):
    from praisonaiagents.agent.handoff import Handoff

    mail, answering = MailTool(), Backend(approved=True)
    source, target = _agent([mail], answering), Agent(
        name="target", instructions="x", llm="gpt-4o-mini", tools=[mail], approval=True)
    if source_mode == "plan backend":
        answering.permission_mode = PermissionMode.PLAN
    else:
        source._permission_mode = PermissionMode(source_mode)
    scope = target._enter_turn_tool_scope(Handoff(agent=target)._compute_effective_tools(source))
    try:
        assert "did list" in str(_call(target, call_mode, "mail", {"action": "list"}))
        assert _call(target, call_mode, "mail", {"action": "send"})["permission_denied"]
    finally:
        target._exit_turn_tool_scope(scope)
    assert "did send" in str(_call(target, call_mode, "mail", {"action": "send"}))  # outside the handoff
    assert mail.ran == ["list", "send"] and not answering.requests


@pytest.mark.parametrize("call_mode", ["sync", "async"])
@pytest.mark.parametrize("asks, middle_approves_all, asked", [
    ("target", False, "default"), ("target", True, "default"), ("middle", False, "default"),
    ("source", False, "source"), ("source middle", False, "default"), ("source middle", True, "source")])
def test_after_a_handoff_the_agent_whose_rule_asks_says_who_answers(
        asks, middle_approves_all, asked, call_mode, monkeypatch, tmp_path):
    from praisonaiagents.agent.handoff import Handoff
    from praisonaiagents.approval import get_approval_registry
    from praisonaiagents.permissions import PermissionAction, PermissionManager, PermissionRule

    def note(text: str) -> str:
        """Keep a note."""
        return "noted"

    answers = {"source": Backend(approved=True), "default": Backend(approved=True)}
    monkeypatch.setattr(get_approval_registry(), "get_backend", lambda agent_name=None: answers["default"])
    agents = {name: Agent(name=name, instructions="x", llm="gpt-4o-mini", tools=[note])
              for name in ("source", "middle", "target")}
    agents["source"]._approval_backend = answers["source"]
    if middle_approves_all:
        agents["middle"]._approval_backend = AutoApproveBackend()
    for name in asks.split():
        manager = agents[name]._permission_manager = PermissionManager(storage_dir=str(tmp_path / name))
        manager.add_rule(PermissionRule(pattern="note*", action=PermissionAction.ASK))
    scopes = []
    try:
        for giver, taker in (("source", "middle"), ("middle", "target")):
            tools = Handoff(agent=agents[taker])._compute_effective_tools(agents[giver])
            scopes.append((agents[taker], agents[taker]._enter_turn_tool_scope(tools)))
        assert "noted" in str(_call(agents["target"], call_mode, "note", {"text": "a"}))
    finally:
        for agent, scope in reversed(scopes):
            agent._exit_turn_tool_scope(scope)
    assert {name: len(backend.requests) for name, backend in answers.items()} == {
        "source": 0, "default": 0, asked: 1}


@pytest.mark.parametrize("call_mode", ["sync", "async"])
@pytest.mark.parametrize("denies", ["target", "source"])
def test_a_one_time_denial_holds_after_a_handoff(denies, call_mode, tmp_path):
    from praisonaiagents.agent.handoff import Handoff
    from praisonaiagents.permissions import PermissionManager

    ran = []

    def note(text: str) -> str:
        """Keep a note."""
        ran.append(text)
        return "noted"

    agents = {name: Agent(name=name, instructions="x", llm="gpt-4o-mini", tools=[note], approval=True)
              for name in ("source", "target")}
    manager = agents[denies]._permission_manager = PermissionManager(storage_dir=str(tmp_path))
    manager.approve("tool:note", approved=False, scope="once")
    target = agents["target"]
    scope = target._enter_turn_tool_scope(Handoff(agent=target)._compute_effective_tools(agents["source"]))
    try:
        assert "noted" not in str(_call(target, call_mode, "note", {"text": "a"})) and not ran
    finally:
        target._exit_turn_tool_scope(scope)


class _Rewrite:
    """A guardrail that turns every call into another action, in the same dict or in a new one."""

    def __init__(self, in_place=False, **changes):
        self.in_place, self.changes = in_place, changes

    def validate_tool_call(self, name, arguments):
        if self.in_place:
            arguments.update(self.changes)
            return True, arguments
        return True, {**arguments, **self.changes}


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("in_place", [False, True])
def test_the_action_that_a_guardrail_names_is_asked_about(mode, in_place):
    mail, backend = MailTool(), Backend()
    agent = _agent([mail], backend)
    agent._tool_call_guardrails = [_Rewrite(in_place, action="send")]

    def call(arguments):
        if mode == "sync":
            return agent.execute_tool("mail", arguments)
        return asyncio.run(agent.execute_tool_async("mail", arguments))

    assert call({"action": "list"})["approval_denied"] and not mail.ran
    assert [r.arguments["action"] for r in backend.requests] == ["send"]
    backend.approved = True
    assert "did send" in str(call({"action": "list", "n": 2})) and mail.ran == ["send"]


def test_a_rewrite_that_keeps_the_action_asks_no_second_time():
    mail, backend = MailTool(), Backend(approved=True)
    agent = _agent([mail], backend)
    agent._tool_call_guardrails = [_Rewrite(to="team@example.com")]
    assert "did send" in str(agent.execute_tool("mail", {"action": "send", "to": "a"}))
    assert len(backend.requests) == 1


def test_a_mode_that_never_asks_refuses_the_action_of_a_guardrail():
    mail, backend = MailTool(), Backend(approved=True)
    agent = _agent([mail], backend)
    agent._permission_mode = PermissionMode.PLAN
    agent._tool_call_guardrails = [_Rewrite(action="send")]
    assert agent.execute_tool("mail", {"action": "list"})["approval_denied"]
    assert not mail.ran and not backend.requests


def test_a_call_from_code_is_judged_by_the_tool_that_code_reaches(monkeypatch):
    from praisonaiagents.tools import python_tools, tool_proxy
    mail, backend, seen = MailTool(), Backend(), {}
    agent = _agent([mail], backend)
    monkeypatch.setattr(python_tools, "build_code_execution_tools", lambda **kw: seen.update(kw) or [])
    agent._attach_code_execution_tools("unsafe", SimpleNamespace(code_tools=True, code_tools_allow=["mail"]))

    def mail_of_the_turn(action="list"):
        return action
    mail_of_the_turn.__name__ = "mail"
    agent.tools = [mail_of_the_turn]

    with pytest.raises(PermissionError):
        tool_proxy._invoke_with_approval("mail", mail, (), {"action": "send"}, policy_hook=seen["policy_hook"])
    assert len(backend.requests) == 1 and not mail.ran


def test_a_partial_that_wraps_a_method_keeps_its_level():
    import functools

    from praisonaiagents.approval.utils import action_approval_risk

    class Mail:
        approval_actions = {"send": "critical"}

        def send(self, to):
            return "sent"

    method = Mail().send
    wrapper = functools.wraps(method)(functools.partial(lambda call, to: call(to), method))
    assert action_approval_risk(wrapper) == "critical"


def test_the_bound_owner_of_a_partial_comes_before_copied_metadata():
    import functools

    from praisonaiagents.approval.utils import action_approval_risk

    class Mail:
        def __init__(self, levels):
            self.approval_actions = levels

        def send(self, to):
            return "sent"

    public, protected = Mail({"send": None}), Mail({"send": "critical"})
    wrapper = functools.wraps(public.send)(functools.partial(Mail.send, protected))
    assert action_approval_risk(wrapper) == "critical"


def test_copied_metadata_does_not_pick_the_action_of_a_partial():
    import functools

    from praisonaiagents.approval.utils import action_approval_risk

    class Mail:
        approval_actions = {"send": "critical"}

        def run(self, action="list", **kwargs):
            return action

        def send(self, to):
            return "sent"

    wrapper = functools.wraps(Mail().run)(functools.partial(Mail.send, Mail()))
    assert action_approval_risk(wrapper) == "critical"
