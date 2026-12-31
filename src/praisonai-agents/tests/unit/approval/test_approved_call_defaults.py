"""One approval covers one call, whether or not the call spells out a tool's defaults."""

import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import get_approval_registry, require_approval
from praisonaiagents.approval.protocols import ApprovalDecision
from praisonaiagents.tools import execute_command, write_file


class _Person:
    """Answers every question the same way and keeps the arguments it was shown."""

    def __init__(self, scope="once"):
        self.shown, self.scope = [], scope

    def request_approval_sync(self, request, timeout=None):
        self.shown.append(dict(request.arguments))
        return ApprovalDecision(approved=True, scope=self.scope)

    async def request_approval(self, request):
        return self.request_approval_sync(request)


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    monkeypatch.setenv("PRAISONAI_TOOL_SAFETY", "off")  # ask about shell tools too
    reg = get_approval_registry()
    old = reg._global_backend
    reg.clear_approved()
    yield reg
    reg._global_backend = old
    reg.clear_approved()


@require_approval("high")
def listing(path: str = ".", recursive: bool = False, limit: int = 30):
    """List."""
    return f"ran {path} {recursive} {limit}"


@require_approval("high")
async def fetching(path: str, limit: int = 30):
    """Fetch."""
    return f"ran {path} {limit}"


def _helper(command: str, timeout: int = 30):
    """Run a command."""
    return execute_command(command, cwd=None, timeout=timeout, env=None)


_helper.__name__ = "execute_command"


def _listing_helper():
    """List."""
    return listing(".", limit=30)


_listing_helper.__name__ = "listing"


def _cases(tmp_path):
    from praisonai_code.cli.features.shell_exec import execute_command as cli_command

    note = {"filepath": str(tmp_path / "n.txt"), "content": "x"}
    for tool, args in [
        (listing, {"path": "/a"}), (listing, {"path": "/a", "limit": 30, "recursive": False}),
        (listing, {}), (listing, {"path": "."}), (_listing_helper, {}),
        (fetching, {"path": "/a"}), (fetching, {"path": "/a", "limit": 30}),
        (execute_command, {"command": "echo ran"}), (execute_command, {"command": "echo ran", "timeout": 30}),
        (_helper, {"command": "echo ran"}), (_helper, {"command": "echo ran", "timeout": 30}),
        (cli_command, {"command": "echo ran"}), (cli_command, {"command": "echo ran", "cwd": None, "timeout": 30}),
        (cli_command, {"command": "echo ran", "timeout": 9}),
        (write_file, note), (write_file, {**note, "encoding": "utf-8"}),
    ]:
        yield tool, args


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("scope", ["once", "session"])
@pytest.mark.parametrize("whose", ["agent", "global"])
def test_an_approved_call_is_asked_about_once(registry, tmp_path, monkeypatch, whose, scope, run_async):
    pytest.importorskip("praisonai_code")
    monkeypatch.chdir(tmp_path)
    for tool, args in _cases(tmp_path):
        person = _Person(scope)
        registry.clear_approved()
        agent = Agent(name="a", instructions="i", tools=[tool], approval=person)
        if whose == "global":
            agent._approval_backend = None
            registry.set_backend(person)
        if run_async:
            result = asyncio.run(agent.execute_tool_async(tool.__name__, dict(args)))
        else:
            result = agent.execute_tool(tool.__name__, dict(args))
        assert person.shown == [args], (tool.__name__, args)
        assert result is True or "ran" in str(result), (tool.__name__, args, result)


def test_the_person_sees_every_argument_that_was_passed(registry):
    class Tool:
        @require_approval()
        def remove(self, path, force=True):
            """Remove."""
            return path, force

    person = _Person()
    registry.set_backend(person)
    Tool().remove("a", force=True)
    registry.clear_approved()
    Tool().remove("a", True)
    assert person.shown == [{"path": "a", "force": True}] * 2


def _covers(registry, approved, call, defaults, tool="tool"):
    registry.clear_approved()
    registry.mark_approved("tool", approved, scope_id="s")
    return registry.is_already_approved(tool, call, scope_id="s", defaults=defaults)


@pytest.mark.parametrize("approved, call, defaults, same", [
    ({"p": 1}, {"p": 1, "n": 30}, {"n": 30}, True),
    ({"p": 1, "n": 30}, {"p": 1}, {"n": 30}, True),
    ({}, {"n": 30}, {"n": 30}, True),
    ({"n": 30, "p": 1}, {"m": None, "p": 1}, {"n": 30, "m": None}, True),
    ({"p": 1}, {"p": 2, "n": 30}, {"n": 30}, False),
    ({"p": 1}, {"p": 1, "n": 31}, {"n": 30}, False),
    ({"p": 1, "n": 31}, {"p": 1}, {"n": 30}, False),
    ({}, {"flag": 1}, {"flag": True}, False),
    ({}, {"n": 30.0}, {"n": 30}, False),
    ({}, {"opts": {"force": 1}}, {"opts": {"force": True}}, False),  # equal in Python
    ({}, {"opts": {"force": True}}, {"opts": {"force": True}}, True),
    ({"p": 1, "extra": 1}, {"p": 1}, {"n": 30}, False),
    ({}, {"m": {1: 1, "a": 1}}, {"m": {1: 2, "a": 1}}, False),  # neither value has a hash
    ({"m": {1: 1, "a": 1}}, {}, {"m": {1: 2, "a": 1}}, False),
])
def test_only_the_same_call_is_covered(registry, approved, call, defaults, same):
    assert _covers(registry, approved, call, defaults) is same


def test_defaults_count_only_for_the_function_that_has_them(registry):
    """Tools that share a name may have other defaults, and an agent's own check knows none."""
    assert _covers(registry, {"command": "ls", "timeout": 30}, {"command": "ls"}, {"timeout": 60}) is False
    assert _covers(registry, {"command": "ls", "timeout": 30}, {"command": "ls"}, None) is False
    assert _covers(registry, {"command": "ls"}, {"command": "ls", "timeout": 30}, {"timeout": 30}, "other") is False


def test_another_agent_is_not_covered(registry):
    registry.mark_approved("tool", {"p": 1}, scope_id="a:1")
    assert not registry.is_already_approved("tool", {"p": 1, "n": 30}, scope_id="a:2", defaults={"n": 30})
    assert registry.is_already_approved("tool", {"p": 1, "n": 30}, scope_id="a:1", defaults={"n": 30})
