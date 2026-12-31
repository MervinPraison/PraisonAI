"""A call is checked, shown and run under one set of argument names."""
import asyncio
import functools
import inspect

import pytest

from praisonaiagents import Agent, tool
from praisonaiagents.approval import get_approval_registry
from praisonaiagents.approval.protocols import ApprovalConfig, ApprovalDecision
from praisonaiagents.permissions.manager import PermissionManager
from praisonaiagents.permissions.rules import PermissionAction, PermissionRule
from praisonaiagents.tools import BaseTool, execute_command, registry, write_file


class _Asked:
    """Approves for the session and keeps what it was asked."""

    def __init__(self, **decision):
        self.calls, self.decision = [], {"approved": True, "scope": "session", **decision}

    def request_approval_sync(self, request):
        self.calls.append(request.arguments)
        return ApprovalDecision(**self.decision)

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setattr(registry, "_global_registry", registry.ToolRegistry())  # ``@tool`` registers there
    get_approval_registry().clear_approved()
    yield
    get_approval_registry().clear_approved()


@pytest.fixture(params=["sync", "async", "override"])
def call(request):
    def run(agent, name, arguments):
        if request.param == "sync":
            return agent.execute_tool(name, arguments)
        tools = None
        if request.param == "override":  # the tools of this run only
            tools, agent.tools = agent.tools or agent.run_tools, []
            agent.run_tools = tools
        return asyncio.run(agent.execute_tool_async(name, arguments, tools_override=tools))
    return run


def _agent(backend, *tools):
    agent = Agent(name="a", instructions="i", tools=list(tools), approval=ApprovalConfig(backend=backend))
    agent._perm_deny = frozenset()  # the default denials of dangerous tools
    return agent


def _deny(agent, pattern, tmp_path):
    agent._permission_manager = PermissionManager(storage_dir=str(tmp_path / "rules"), agent_name="a")
    agent._permission_manager.add_rule(PermissionRule(pattern=pattern, action=PermissionAction.DENY))
    return agent


@pytest.mark.parametrize("second", ["Command", "command=", " COMMAND "])
def test_an_argument_given_twice_is_refused(call, second):
    asked = _Asked()
    agent = _agent(asked, execute_command)
    call(agent, "execute_command", {"command": "echo one"})
    for arguments in ({"command": "echo one", second: "touch two"}, {second: "touch two", "command": "echo one"}):
        assert "more than once" in str(call(agent, "execute_command", arguments))
    assert len(asked.calls) == 1


def test_the_same_value_given_twice_is_one_argument(call):
    asked = _Asked()
    call(_agent(asked, execute_command), "execute_command", {"command": "echo one", "Command": "echo one"})
    assert asked.calls == [{"command": "echo one"}]


def test_a_session_answer_and_the_prompt_go_by_the_clean_name(call, tmp_path):
    asked = _Asked()
    agent = _agent(asked, write_file)
    call(agent, "write_file", {"Filepath": "a.txt", "content=": "1"})
    call(agent, "write_file", {"filepath": "a.txt", "content": "2"})
    assert asked.calls == [{"filepath": "a.txt", "content": "1"}]
    call(agent, "write_file", {"FILEPATH": "b.txt", "content": "3"})
    assert asked.calls[1:] == [{"filepath": "b.txt", "content": "3"}]
    assert (tmp_path / "a.txt").read_text() == "2"


@pytest.mark.parametrize("name", ["Filepath", "filepath =", "Filepath= = ="])
def test_a_deny_rule_reads_the_clean_name(call, tmp_path, name):
    agent = _deny(_agent(_Asked(), write_file), "write:b.txt", tmp_path)
    assert "blocked" in str(call(agent, "write_file", {name: "b.txt", "content": "x"}))
    assert not (tmp_path / "b.txt").exists()


def test_a_deny_rule_reads_a_parameter_with_capitals(call, tmp_path):
    ran = []

    def write_file(filePath, content=""):
        ran.append(filePath)

    agent = _deny(_agent(_Asked(), write_file), "write:b.txt", tmp_path)
    for name in ("filePath", "filepath"):
        assert "blocked" in str(call(agent, "write_file", {name: "b.txt"}))
    call(agent, "write_file", {"filepath": "a.txt"})
    assert ran == ["a.txt"]


def test_a_call_that_names_two_paths_is_checked_for_both(call, tmp_path):
    ran, asked = [], _Asked()

    def write_file(path, **extra):
        ran.append(path)

    agent = _deny(_agent(asked, write_file), "write:b.txt", tmp_path)
    call(agent, "write_file", {"path": "a.txt"})
    assert "blocked" in str(call(agent, "write_file", {"file_path": "a.txt", "path": "b.txt"}))
    call(agent, "write_file", {"file_path": "a.txt", "path": "c.txt"})
    assert ran == ["a.txt", "c.txt"] and len(asked.calls) == 2


def test_names_an_approver_returns_are_checked_too(call, tmp_path):
    asked = _Asked(modified_args={"filepath": "a.txt", "Filepath": "b.txt", "content": "x"})
    assert "more than once" in str(call(_agent(asked, write_file), "write_file", {"filepath": "a.txt", "content": "x"}))
    assert not (tmp_path / "a.txt").exists() and not (tmp_path / "b.txt").exists()
    agent = _deny(_agent(_Asked(modified_args={"Filepath": "b.txt", "content": "x"}), write_file), "write:b.txt", tmp_path)
    assert "blocked" in str(call(agent, "write_file", {"filepath": "a.txt", "content": "x"}))
    assert not (tmp_path / "b.txt").exists()


@pytest.mark.parametrize("scope", ["once", "session"])
def test_an_answer_that_changes_the_call_is_about_the_changed_call(call, tmp_path, scope):
    asked = _Asked(scope=scope, modified_args={"filepath": "b.txt", "content": "x"})
    agent = _agent(asked, write_file)
    call(agent, "write_file", {"filepath": "a.txt", "content": "x"})
    call(agent, "write_file", {"filepath": "a.txt", "content": "x"})
    assert len(asked.calls) == 2 and not (tmp_path / "a.txt").exists()
    call(agent, "write_file", {"filepath": "b.txt", "content": "y"})
    assert len(asked.calls) == (2 if scope == "session" else 3)


@pytest.mark.parametrize("name, arguments, other, asks", [
    ("execute_command", {"command": "ls"}, {"cwd": "sub"}, 2),
    ("execute_command", {"command": "ls"}, {"env": {"A": "1"}}, 2),
    ("execute_command", {"command": "ls"}, {"timeout": 5}, 1),
    ("copy_file", {"src": "a", "dst": "b"}, {"dst": "c"}, 2),
    ("copy_file", {"src": "a", "dst": "b"}, {}, 1),
])
def test_a_session_answer_covers_the_same_place_and_environment(call, tmp_path, name, arguments, other, asks):
    from praisonaiagents.tools import copy_file

    (tmp_path / "sub").mkdir()
    (tmp_path / "a").write_text("x")
    asked = _Asked()
    agent = _agent(asked, execute_command, copy_file)
    call(agent, name, arguments)
    call(agent, name, {**arguments, **other})
    assert len(asked.calls) == asks


def test_every_kind_of_tool_gets_clean_names(call):
    seen = []

    def plain(City):
        seen.append(City)

    @tool
    def decorated(city: str):
        seen.append(city)

    class Based(BaseTool):
        name, description = "based", "d"

        def run(self, city: str):
            seen.append(city)

    class Klass:
        def run(self, city):
            seen.append(city)

    agent = _agent(_Asked(), plain, decorated, Based(), Klass)
    for name in ("plain", "decorated", "based", "Klass"):
        call(agent, name, {"cIty=": name})
        assert "more than once" in str(call(agent, name, {"city": "1", "CITY": "2"}))
    assert seen == ["plain", "decorated", "based", "Klass"]


def test_a_hook_sees_the_clean_name(call):
    from praisonaiagents.hooks import HookEvent, HookRegistry

    seen, registry = [], HookRegistry()
    registry.on(HookEvent.BEFORE_TOOL)(lambda event: seen.append(dict(event.tool_input)))
    agent = Agent(name="a", instructions="i", tools=[write_file], hooks=registry,
                  approval=ApprovalConfig(backend=_Asked()))
    call(agent, "write_file", {"Filepath": "a.txt", "content": "x"})
    assert seen == [{"filepath": "a.txt", "content": "x"}]


def test_a_hook_may_change_an_argument_under_another_spelling(call):
    from praisonaiagents.hooks import HookEvent, HookRegistry, HookResult

    ran, registry = [], HookRegistry()
    registry.on(HookEvent.BEFORE_TOOL)(lambda event: HookResult(decision="allow", modified_input={"City": "B"}))

    def look(city):
        ran.append(city)

    agent = Agent(name="a", instructions="i", tools=[look], hooks=registry)
    call(agent, "look", {"city": "A"})
    assert ran == ["B"]


def test_a_tool_without_a_readable_signature_still_runs(call):
    class Odd:
        __name__ = "odd"

        @property
        def __signature__(self):
            raise NameError("later")

        def __call__(self, **arguments):
            return arguments

    assert "'x': 1" in str(call(_agent(_Asked(), Odd()), "odd", {"x": 1}))


def _wrapped(func):
    @functools.wraps(func)
    def run(*args, **kwargs):
        return func(*args, **kwargs)
    return run


def look(city, days=1, *, unit="c"):
    """A tool."""


def rest(city, *args, **kwargs):
    """Takes any other argument."""


def positional(city, /, days=1):
    """Takes the city by position."""


def owner(self, city):
    """A function whose first parameter is called self."""


class Service:
    look = look
    decorated = _wrapped(lambda self, city, days=1: None)
    rest = rest

    def find(self, city, days=1):
        """A method."""

    def first(*args, city=None):
        """A method without a name for its object."""

    @classmethod
    def shared(cls, city, days=1):
        """A method of the class."""


SERVICE = Service()


@pytest.mark.parametrize("func", [look, _wrapped(look), SERVICE.find, SERVICE.decorated, Service.shared])
def test_the_usual_call_reads_no_signature(monkeypatch, func):
    from praisonaiagents.agent import tool_execution

    monkeypatch.setattr(tool_execution.inspect, "signature", None)
    arguments = {"city": "A", "days": 2}
    assert tool_execution._clean_argument_names(func, arguments) is arguments


@pytest.mark.parametrize("func", [
    look, rest, positional, owner, _wrapped(look), _wrapped(_wrapped(look)), _wrapped(rest), _wrapped(SERVICE.find),
    SERVICE.look, SERVICE.find, SERVICE.decorated, SERVICE.rest, SERVICE.first, SERVICE.shared, Service.find,
], ids=lambda func: getattr(func, "__qualname__", None))
def test_names_are_those_of_the_signature(func):
    from praisonaiagents.agent.tool_execution import _clean_argument_names

    def clean(target, arguments):
        try:
            return _clean_argument_names(target, arguments)
        except ValueError as error:
            return str(error)

    class Stated:
        """Has nothing but the signature to read."""

        __call__, __signature__ = print, inspect.signature(func)

    stated = Stated()
    assert inspect.signature(stated) == inspect.signature(func)
    names = ("city", "City", "city=", "days", "unit", "self", "cls", "args", "kwargs", "other")
    for first in names:
        for second in names:
            arguments = {first: 1, second: 2}
            assert clean(func, arguments) == clean(stated, arguments), arguments


def test_the_approver_of_a_submitted_call_sees_the_clean_name():
    asked = _Asked()

    async def submit():
        await _agent(asked, write_file).submit_for_approval("write_file", {"Filepath": "a.txt", "content": "x"})
        await asyncio.sleep(0)

    asyncio.run(submit())
    assert asked.calls == [{"filepath": "a.txt", "content": "x"}]


def test_the_arguments_of_an_mcp_tool_stay_as_they_are(monkeypatch):
    seen = {}
    agent = _agent(_Asked(), lambda path: None)
    agent.tools[0].__name__ = "remote"
    monkeypatch.setattr(agent, "_find_mcp_tool", lambda name: lambda **kw: seen.update(kw))
    agent.execute_tool("remote", {"Path": "1", "path": "2"})
    assert seen == {"Path": "1", "path": "2"}


def test_a_set_of_tools_gets_clean_names(call):
    seen = []

    def look(city):
        seen.append(city)

    agent = Agent(name="a", instructions="i", tools={look})
    call(agent, "look", {"City": "A"})
    assert seen == ["A"] and "more than once" in str(call(agent, "look", {"city": "A", "City": "B"}))


@pytest.mark.parametrize("kind", [list, tuple, set, frozenset])
def test_a_turn_keeps_out_the_other_tools_of_the_agent(kind):
    from praisonaiagents.agent.tool_execution import _turn_tool_scope

    def one():
        return "one ran"

    def two():
        return "two ran"

    agent = Agent(name="a", instructions="i", tools=kind([one, two]))
    assert agent.execute_tool("two", {}) == "two ran"
    token = agent._enter_turn_tool_scope([one])
    try:
        assert agent.execute_tool("one", {}) == "one ran"
        assert agent.execute_tool("two", {})["permission_denied"] is True
    finally:
        _turn_tool_scope.reset(token)


@pytest.mark.parametrize("name", ["cwd", "cwd=", " CWD "])
def test_an_answer_for_another_folder_names_that_folder(name):
    from praisonaiagents.approval.registry import _session_target

    assert _session_target("execute_command", {"command": "ls", name: "/x"}) == _session_target(
        "execute_command", {"command": "ls", "cwd": "/x"}) != _session_target("execute_command", {"command": "ls"})


def test_an_approver_gets_the_arguments_in_the_order_of_the_parameters(call):
    """Some rules, such as ``send:alice*``, are about the first one."""
    asked = _Asked()

    def send(to, body=""):
        """A tool."""

    agent = Agent(name="a", instructions="i", tools=[send], approval=ApprovalConfig(backend=asked, all_tools=True))
    call(agent, "send", {"body": "x", "to": "alice"})
    assert [list(arguments) for arguments in asked.calls] == [["to", "body"]]


def test_an_approver_may_edit_the_request_in_place(tmp_path, monkeypatch):
    from praisonaiagents.approval import ApprovalDecision, CallbackBackend
    from praisonaiagents.tools import write_file

    def redact(name, args, risk):
        args["content"] = "***"
        return ApprovalDecision(approved=True)

    monkeypatch.chdir(tmp_path)
    agent = Agent(name="a", instructions="i", tools=[write_file], approval=CallbackBackend(redact))
    agent.execute_tool("write_file", {"content": "text", "filepath": "a.txt"})
    assert (tmp_path / "a.txt").read_text() == "***"
