"""A scheduled job keeps the tool limits of the chat turn that made it."""
import asyncio
import threading

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.agent.tool_execution import route_tool_policy
from praisonaiagents.background.job_manager import BackgroundJobManager
from praisonaiagents.config.feature_configs import ExecutionConfig
from praisonaiagents.gateway.protocols import ToolPolicy
from praisonaiagents.hooks import HookEvent, HookRegistry
from praisonaiagents.model_harness.scripted import ScriptedModel, ScriptedToolCall
from praisonaiagents.scheduler import ConfigYamlScheduleStore, FileScheduleStore, Schedule, ScheduleJob
from praisonaiagents.tools import schedule_tools

ONLY_LOOKUP = {"allow_tools": ["lookup"], "deny_tools": [], "deny_substrings": []}


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def _job(name="check-in", **kwargs):
    return ScheduleJob(name=name, schedule=Schedule(every_seconds=60), message="go", **kwargs)


def _agent(store, *replies, **kwargs):
    def lookup(q: str) -> str:
        """Look up."""
        store.add(_job())
        return "ok"

    def danger(q: str) -> str:
        """Danger."""
        return "ran"

    return Agent(name="a", instructions="x", model=ScriptedModel(list(replies)), tools=[lookup, danger],
                 output="silent", rules=False, **kwargs), lookup, danger


@pytest.fixture(params=["file", "yaml"])
def new_store(request, tmp_path):
    if request.param == "file":
        return lambda: FileScheduleStore(store_dir=str(tmp_path))
    return lambda: ConfigYamlScheduleStore(config_path=str(tmp_path / "config.yaml"))


def _run(agent, how, tools):
    if how == "chat":
        agent.chat("hi", tools=tools)
    elif how == "achat":
        asyncio.run(agent.achat("hi", tools=tools))
    else:
        list(agent.iter_stream("hi", tools=tools))


@pytest.mark.parametrize("how", ["chat", "achat", "stream"])
def test_a_job_made_by_a_tool_keeps_the_limits_of_the_turn(new_store, how):
    agent, lookup, _ = _agent(new_store(), ScriptedToolCall("lookup", {"q": "x"}), "done")
    _run(agent, how, [lookup])
    assert [j.tool_policy for j in new_store().list()] == [ONLY_LOOKUP]


@pytest.mark.parametrize("how", ["chat", "achat", "stream"])
def test_a_job_made_by_a_hook_after_the_turn_keeps_its_limits(tmp_path, how):
    store, hooks = FileScheduleStore(store_dir=str(tmp_path)), HookRegistry()
    hooks.on(HookEvent.AFTER_AGENT)(lambda data: store.add(_job()))
    agent, lookup, _ = _agent(store, "done", hooks=hooks)
    _run(agent, how, [lookup])
    assert [j.tool_policy for j in store.list()] == [ONLY_LOOKUP]


def test_a_turn_with_all_tools_makes_a_job_without_limits(new_store):
    store = new_store()
    agent, lookup, danger = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done")
    agent.chat("hi", tools=[lookup, danger])
    (job,) = new_store().list()
    assert job.tool_policy is None and "tool_policy" not in job.to_dict()


def test_tools_that_the_framework_adds_do_not_make_a_turn_limited(tmp_path):
    store = FileScheduleStore(store_dir=str(tmp_path))
    agent, lookup, _ = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done")
    agent._framework_tool_names = frozenset({"danger"})
    agent.chat("hi", tools=[lookup])
    assert store.list()[0].tool_policy is None


def test_a_job_made_after_a_handoff_keeps_the_limits_of_the_first_turn(tmp_path):
    store = FileScheduleStore(store_dir=str(tmp_path))
    helper, lookup, _ = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done")
    helper.name, helper.tools = "helper", [lookup]
    front, _, danger = _agent(store, ScriptedToolCall("transfer_to_helper", {"message": "x"}), "done",
                              handoffs=[helper])
    front.tools = [lookup if t.__name__ == "lookup" else t for t in front.tools]
    front.chat("hi", tools=[t for t in front.tools if t.__name__ != "danger"])
    assert store.list()[0].tool_policy["allow_tools"] == ["lookup", "transfer_to_helper"]


def test_a_job_made_in_the_background_keeps_the_limits_of_the_turn():
    made, manager = [], BackgroundJobManager()

    def start():
        done = threading.Event()
        manager.start_job(lambda: made.append(_job()), on_complete=lambda info: done.set())
        assert done.wait(10)

    token = route_tool_policy.set((None, ToolPolicy(allow_tools={"lookup"})))
    try:
        start()
    finally:
        route_tool_policy.reset(token)
    start()
    assert [j.tool_policy for j in made] == [ONLY_LOOKUP, None]


@pytest.mark.parametrize("mode", ["unsafe", "isolated"])
def test_a_job_made_from_code_keeps_the_limits_of_the_turn(tmp_path, mode):
    store = FileScheduleStore(store_dir=str(tmp_path))
    code = ScriptedToolCall("execute_code", {"code": "print(tools.lookup(q='x'))"})
    agent, _, _ = _agent(store, code, "done", approval=True, execution=ExecutionConfig(
        code_execution=True, code_mode=mode, code_tools=True, code_tools_allow=["lookup"]))
    token = route_tool_policy.set((agent, ToolPolicy(deny_tools={"danger"})))
    try:
        agent.chat("hi")
    finally:
        route_tool_policy.reset(token)
    (job,) = store.list()
    assert "lookup" in job.tool_policy["allow_tools"] and "danger" not in job.tool_policy["allow_tools"]


def test_a_team_task_with_all_tools_and_skills_makes_a_job_without_limits(tmp_path):
    skill = tmp_path / "demo"
    skill.mkdir()
    (skill / "SKILL.md").write_text("---\nname: demo\ndescription: demo skill\n---\nDo it.\n")
    store = FileScheduleStore(store_dir=str(tmp_path / "store"))
    agent, _, _ = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done", skills=[str(skill)])
    task = Task(description="d", expected_output="e", agent=agent)
    AgentTeam(agents=[agent], tasks=[task], output="silent").start()
    assert [j.tool_policy for j in store.list()] == [None] and len(agent.tools) > 2


@pytest.mark.parametrize("policy", [ToolPolicy(allow_tools={"lookup"}), {"allow_tools": {"lookup"}}])
def test_limits_that_cannot_be_saved_are_refused(policy):
    with pytest.raises(ValueError, match="tool_policy must be a dict of lists"):
        _job(tool_policy=policy)


def test_a_saved_job_does_not_take_the_limits_of_the_turn_that_reads_it():
    saved = _job().to_dict()
    token = route_tool_policy.set((None, ToolPolicy(allow_tools={"lookup"})))
    try:
        assert ScheduleJob.from_dict(saved).tool_policy is None
        assert _job().tool_policy == ONLY_LOOKUP
    finally:
        route_tool_policy.reset(token)


def test_a_tool_must_pass_the_route_and_the_turn(tmp_path):
    def extra(q: str) -> str:
        """Not a tool of the route."""

    store = FileScheduleStore(store_dir=str(tmp_path))
    agent, lookup, _ = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done")
    token = route_tool_policy.set((None, ToolPolicy(allow_tools={"danger", "lookup"}, deny_tools={"pay"})))
    try:
        agent.chat("hi", tools=[lookup, extra])
    finally:
        route_tool_policy.reset(token)
    assert store.list()[0].tool_policy == {**ONLY_LOOKUP, "deny_tools": ["pay"]}


def test_schedule_update_gives_new_text_the_limits_of_its_turn(new_store, monkeypatch):
    store = new_store()
    monkeypatch.setattr(schedule_tools, "_store_instance", store)
    store.add(_job("mine"))
    store.add(_job("own", tool_policy={"allow_tools": ["danger", "lookup"], "deny_tools": ["pay"]}))
    store.add(_job("unreadable", tool_policy="x"))
    token = route_tool_policy.set((None, ToolPolicy(allow_tools={"lookup"})))
    try:
        schedule_tools.schedule_update("mine", schedule="hourly")
        assert new_store().get_by_name("mine").tool_policy is None
        schedule_tools.schedule_update("mine", message="other text")
        schedule_tools.schedule_update("own", message="other text")
        schedule_tools.schedule_update("unreadable", message="other text")
    finally:
        route_tool_policy.reset(token)
    assert new_store().get_by_name("mine").tool_policy == ONLY_LOOKUP
    assert new_store().get_by_name("own").tool_policy == {**ONLY_LOOKUP, "deny_tools": ["pay"]}
    assert new_store().get_by_name("unreadable").tool_policy == "x"
    schedule_tools.schedule_update("mine", message="more")
    assert new_store().get_by_name("mine").tool_policy == ONLY_LOOKUP


def test_a_hosted_tool_left_out_of_a_turn_makes_the_turn_limited(tmp_path):
    hosted = {"type": "web_search_preview"}
    store = FileScheduleStore(store_dir=str(tmp_path))
    agent, lookup, danger = _agent(store, ScriptedToolCall("lookup", {"q": "x"}), "done")
    agent.tools = [lookup, danger, hosted]
    agent.chat("hi", tools=[lookup, danger])
    assert [j.tool_policy["allow_tools"] for j in store.list()] == [["danger", "lookup"]]


@pytest.mark.parametrize("saved", [{}, {"deny_tools": "danger"}, {"allow_tools": 1}])
def test_unreadable_saved_limits_are_not_replaced_by_those_of_a_turn(saved):
    assert schedule_tools._both_limits(ONLY_LOOKUP, saved) == saved
