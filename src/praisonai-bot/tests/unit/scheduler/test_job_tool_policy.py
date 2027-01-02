"""A scheduled job runs with the tools that its ``tool_policy`` leaves to the agent."""
import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent.router_agent import RouterAgent
from praisonaiagents.agent.tools_placement import close_tools_sandbox
from praisonaiagents.gateway import RouteBinding
from praisonaiagents.gateway.protocols import ToolPolicy
from praisonaiagents.managed.shared_compute import SharedCompute
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedToolCall
from praisonaiagents.scheduler import FileScheduleStore, Schedule, ScheduleJob
from praisonai_bot.bots._session import BotSessionManager
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.scheduler.executor import ScheduledAgentExecutor, job_tool_limits


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _job(**kwargs):
    return ScheduleJob(name="j", schedule=Schedule(every_seconds=60), message="go", **kwargs)


def _agent(replies, on_lookup=lambda: None):
    ran = []

    def lookup(q: str) -> str:
        """Look up."""
        on_lookup()
        return "ok"

    def danger(q: str) -> str:
        """Danger."""
        ran.append(q)
        return "ran"

    model = ScriptedModel(replies)
    return Agent(name="a", instructions="x", model=model, tools=[lookup, danger],
                 output="silent", rules=False), model, ran


def _execute(runner, agent, job):
    if runner == "executor":
        return asyncio.run(ScheduledAgentExecutor(Mock(spec=["mark_run"]), lambda _id: agent)._execute_one(job))
    bot = Mock()
    bot.get_agent.return_value = agent
    host = Mock(_bots={"t": bot})
    host._enforce_pinned_model.return_value = None
    return asyncio.run(BotOS._execute_schedule_job(host, job))


def _offered(request):
    return [t["function"]["name"] for t in request.tools or []]


CALL_DANGER = [ScriptedToolCall("danger", {"q": "x"}), "done"]


class _Filter:
    """A policy that is not a ``ToolPolicy``."""

    def filter_tools(self, tools):
        return [t for t in tools if t.__name__ != "danger"]


class _OwnRule(ToolPolicy):
    def is_tool_allowed(self, tool):
        return self._tool_name(tool) != "danger"


@pytest.mark.parametrize("runner", ["executor", "botos"])
@pytest.mark.parametrize("policy", [
    RouteBinding(agent="a", allow_tools=["lookup"]).tool_policy(),
    RouteBinding(agent="a", deny_tools=["danger"]).tool_policy(),
    ToolPolicy(deny_substrings=["DANG"]),
    _Filter(),
    _OwnRule(),
], ids=["allow", "deny", "substring", "custom", "subclass"])
def test_a_job_made_on_a_limited_route_runs_with_the_tools_of_the_route(tmp_path, runner, policy):
    store = FileScheduleStore(store_dir=str(tmp_path))
    agent, model, ran = _agent([ScriptedToolCall("lookup", {"q": "x"}), "done", *CALL_DANGER],
                               on_lookup=lambda: store.add(_job()))
    asyncio.run(BotSessionManager(platform="telegram").chat(agent, "u", "hi", tool_policy=policy))
    (job,) = FileScheduleStore(store_dir=str(tmp_path)).list()
    assert job.tool_policy["allow_tools"] == ["lookup"]  # holds for another agent too
    _execute(runner, agent, job)
    assert _offered(model.requests[2]) == ["lookup"] and not ran
    assert len(agent.tools) == 2


@pytest.mark.parametrize("runner", ["executor", "botos"])
def test_an_open_route_and_an_old_job_change_nothing(tmp_path, runner):
    store = FileScheduleStore(store_dir=str(tmp_path))
    agent, model, ran = _agent([ScriptedToolCall("lookup", {"q": "x"}), "done", *CALL_DANGER],
                               on_lookup=lambda: store.add(_job()))
    asyncio.run(BotSessionManager(platform="telegram").chat(agent, "u", "hi"))
    job = store.list()[0]
    assert "tool_policy" not in job.to_dict()
    _execute(runner, agent, job)
    assert _offered(model.requests[2]) == ["lookup", "danger"] and ran == ["x"]


@pytest.mark.parametrize("target", ["isolated", "main"])
@pytest.mark.parametrize("saved", [{}, {"allow_tools": []}, {"allow_tools": "danger"}, {"allowed": ["danger"]}, [], "x"])
def test_a_job_with_no_allowed_or_unreadable_tools_runs_without_tools(saved, target, caplog):
    agent, model, ran = _agent(CALL_DANGER)
    job = ScheduleJob.from_dict(_job(session_target=target, tool_policy=saved).to_dict())
    result = _execute("executor", agent, job)
    assert result.status == "succeeded", result.error
    assert not _offered(model.requests[0]) and not ran
    assert ("Remove the job and add it again" in caplog.text) == (saved != {"allow_tools": []})


def test_a_job_made_by_a_limited_run_has_the_same_limits(tmp_path):
    store, limits, seen = FileScheduleStore(store_dir=str(tmp_path)), {"deny_tools": ["danger", "pay"]}, []

    def on_lookup():
        store.add(_job())
        seen.append(len(agent.tools))

    agent, _, _ = _agent([ScriptedToolCall("lookup", {"q": "x"}), "done"], on_lookup=on_lookup)
    executor = ScheduledAgentExecutor(Mock(spec=["mark_run"]), lambda _id: agent)

    async def run_and_make_another():
        await executor._execute_one(_job(tool_policy=limits))
        return _job()

    assert asyncio.run(run_and_make_another()).tool_policy is None
    assert store.list()[0].tool_policy["deny_tools"] == ["danger", "pay"]
    assert seen == [2]  # other turns of the agent keep its tools


def test_a_job_made_after_a_limited_turn_has_no_limits():
    agent, _, _ = _agent(["done"])

    async def turn_then_job():
        await BotSessionManager(platform="telegram").chat(
            agent, "u", "hi", tool_policy=ToolPolicy(allow_tools={"lookup"}))
        return _job()

    assert asyncio.run(turn_then_job()).tool_policy is None


def test_an_agent_without_a_tools_argument_is_limited_for_the_run_only():
    def lookup():
        pass

    def danger():
        pass

    class Room:
        tools, seen = [lookup, danger], None

        def chat(self, prompt, **kwargs):
            assert "tools" not in kwargs
            self.seen = list(self.tools)
            return "done"

    room = Room()
    _execute("botos", room, _job(tool_policy={"allow_tools": ["lookup"]}))
    assert room.seen == [lookup] and room.tools == [lookup, danger]


def test_a_limited_run_does_not_change_the_tools_of_a_router_agent():
    def lookup():
        pass

    agent = RouterAgent(name="r", instructions="x", models=["gpt-4o-mini"], tools=[lookup], output="silent")
    with job_tool_limits(_job(tool_policy={"allow_tools": []}), agent) as limits:
        assert limits == {"tools": []} and agent.tools == [lookup]


@pytest.mark.parametrize("policy", [_Filter(), ToolPolicy(deny_tools={"danger"})], ids=["custom", "deny"])
def test_a_job_keeps_the_tools_of_an_mcp_server_by_name(monkeypatch, policy):
    def tool(name):
        def call():
            """Call."""
        call.__name__ = name
        return call

    class Server(list):
        __name__ = "server"

        def limited_to(self, keep):
            return Server(t for t in self if keep(t))

        def get_tools(self):
            return list(self)

    monkeypatch.setitem(sys.modules, "praisonaiagents.mcp.mcp", SimpleNamespace(MCP=Server))
    agent, made = SimpleNamespace(tools=[Server([tool("look"), tool("pay")]), tool("danger")]), []
    restore = BotSessionManager._apply_tool_policy(agent, policy)
    forget = BotSessionManager._note_tool_policy(agent, policy)
    made.append(_job())
    forget()
    restore()
    assert made[0].tool_policy["allow_tools"] == ["look", "pay"]


@pytest.mark.parametrize("runner", ["executor", "botos"])
def test_the_first_limited_run_uses_the_sandbox_and_the_skills_of_the_agent(tmp_path, monkeypatch, runner):
    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: demo skill\n---\nDo it.\n")
    where = []

    def place(name):
        def lookup(q: str) -> str:
            """Look up."""
            where.append(name)
            return "ok"
        return lookup

    monkeypatch.setattr(SharedCompute, "__init__", lambda self, _place: setattr(self, "_patched", []))
    monkeypatch.setattr(SharedCompute, "build_tools", lambda self: [place("sandbox")])
    monkeypatch.setattr(SharedCompute, "shutdown", lambda self: None)
    model = ScriptedModel([ScriptedToolCall("lookup", {"q": "x"}), "done"])
    agent = Agent(name="a", instructions="x", model=model, tools=[place("host")], tools_run_on="docker",
                  skills=[str(skill)], output="silent", rules=False)
    _execute(runner, agent, _job(tool_policy={"deny_tools": ["danger"]}))
    close_tools_sandbox(agent)
    assert where == ["sandbox"] and "read_file" in _offered(model.requests[0])


def test_a_limited_run_says_how_many_tools_it_has(caplog):
    caplog.set_level(logging.INFO)
    agent, _, _ = _agent(["done"])
    _execute("executor", agent, _job(tool_policy={"allow_tools": ["lookup"]}))
    assert "runs with 1 of 2 tools (its 'tool_policy')" in caplog.text


def test_a_lone_tool_counts_as_a_list_of_one():
    def lookup():
        pass

    agent = Mock(tools=lookup, chat=lambda prompt, tools=None: None)
    with job_tool_limits(_job(tool_policy={"allow_tools": ["lookup"]}), agent) as limits:
        assert limits == {"tools": [lookup]}


def test_a_backend_job_with_limits_fails_and_names_the_setting(caplog):
    result = _execute("executor", None, _job(backend="claude-code", tool_policy={"allow_tools": ["lookup"]}))
    assert result.status == "failed" and "tool_policy" in result.error and "backend" in result.error
    assert result.error in caplog.text


@pytest.mark.parametrize("value", [0, False, "", {}])
def test_a_deny_list_that_is_not_a_list_offers_no_tool(value):
    class Target:
        tools = ["danger"]

        def chat(self, message, tools=None):
            return "ok"

    with job_tool_limits(_job(tool_policy={"allow_tools": ["danger"], "deny_tools": value}), Target()) as limits:
        assert limits == {"tools": []}


def test_an_agent_with_a_cli_backend_does_not_run_a_limited_job():
    class Target:
        def __init__(self):
            self._cli_backend = object()

    with pytest.raises(ValueError, match="cli_backend"):
        with job_tool_limits(_job(tool_policy={"allow_tools": []}), Target()):
            pass


def test_a_job_does_not_run_if_its_limits_cannot_be_applied():
    class Fixed:
        tools = property(lambda self: ["danger"])

        def chat(self, message):
            return "ran"

    with pytest.raises(ValueError, match="cannot be applied"):
        with job_tool_limits(_job(tool_policy={"allow_tools": []}), Fixed()):
            pass


def test_a_room_with_a_cli_backed_member_does_not_run_a_limited_job():
    class Member:
        def __init__(self):
            self._cli_backend = object()

    class Room:
        def __init__(self):
            self.agents = {"a": Member()}

    with pytest.raises(ValueError, match="cli_backend"):
        with job_tool_limits(_job(tool_policy={"allow_tools": []}), Room()):
            pass


def test_a_limited_job_prepares_the_members_of_a_room(monkeypatch):
    member = Agent(name="m", instructions="x", model=ScriptedModel([]), output="silent", rules=False)
    ready = []
    monkeypatch.setattr(member, "_ensure_skills_ready", lambda: ready.append(True))

    class Room:
        def __init__(self):
            self.agents, self.tools = {"m": member}, []

        def chat(self, message):
            return "ok"

    with job_tool_limits(_job(tool_policy={"allow_tools": []}), Room()):
        assert ready == [True]
