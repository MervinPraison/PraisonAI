"""Restoring a session named by the YAML itself (``declared_session``)."""

import asyncio
import copy
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from praisonai.agents_generator import AgentsGenerator
from praisonai.framework_adapters.base import BaseFrameworkAdapter
from praisonai.framework_adapters.praisonai_adapter import PraisonAIAdapter

HISTORY = PraisonAIAdapter._SESSION_CHAT_HISTORY_KEY


@pytest.fixture
def store(monkeypatch, tmp_path):
    from praisonaiagents.session import store as store_module

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(store_module, "_default_store", None)
    return store_module.get_default_session_store()


def _team(count, process="sequential", description="Do {}"):
    from praisonaiagents import Agent, AgentTeam, Task

    agents = [Agent(name=f"A{i}", instructions="help", llm="gpt-4o-mini") for i in range(count)]
    tasks = [
        Task(name=f"t{i}", description=description.format(i), expected_output="text",
             agent=agent, variables={"own": i})
        for i, agent in enumerate(agents)
    ]
    extra = {"manager_llm": "gpt-4o-mini"} if process == "hierarchical" else {}
    return AgentTeam(agents=agents, tasks=tasks, process=process, **extra)


def _save(store, statuses, process="sequential"):
    team = _team(len(statuses), process)
    team.set_state("seen", 1)
    for task, status in zip(team.tasks.values(), statuses):
        task.status = status
        task.retry_count = 2
        task.result = f"old {task.name}"
        task.variables = {"own": "saved"}
    assert team.save_session_state("job")
    return _saved(store)


def _saved(store):
    return copy.deepcopy(store.get_session("job").metadata["team_session_state"])


def _arun(team, tasks=(), **cli_config):
    """Drive the adapter's one run path up to the kickoff; return what it saw."""
    adapter = PraisonAIAdapter()
    seen = []

    async def astart():
        seen.extend((t.status, getattr(t.result, "raw", t.result)) for t in team.tasks.values())
        raise RuntimeError("stop here")

    with patch.object(adapter, "_build_agents_and_tasks", return_value=({}, list(tasks))), \
         patch.object(adapter, "_build_team", return_value=team), \
         patch.object(adapter, "_astart_interactive_runtime", new=AsyncMock(return_value=None)), \
         patch.object(team, "astart", astart), \
         pytest.raises(RuntimeError, match="stop here"):
        asyncio.run(adapter.arun({}, [{"model": "gpt-4o-mini"}], "topic", cli_config=cli_config))
    return seen


@pytest.mark.parametrize("process", ["sequential", "hierarchical"])
@pytest.mark.parametrize(
    ("statuses", "kept"),
    [
        (["completed", "completed"], 0),
        (["completed", "failed", "failed"], 1),
        (["completed", "failed", "completed"], 1),
        (["completed", "not started"], 1),
        (["failed", "not started"], 0),
        (["completed"] * 11 + ["failed"], 11),
    ],
)
def test_only_the_tasks_before_the_stop_are_restored(store, process, statuses, kept):
    before = _save(store, statuses, process)
    team = _team(len(statuses), process)
    seen = _arun(team, resume_session="job", auto_save="job", declared_session=True)

    assert seen[:kept] == [("completed", f"old t{i}") for i in range(kept)]
    assert seen[kept:] == [("not started", None)] * (len(statuses) - kept)
    due = list(team.tasks.values())[kept:]
    assert [task.retry_count for task in due] == [0] * len(due)
    assert [task.variables for task in due] == [{"own": i} for i in range(kept, len(statuses))]
    assert team.get_state("seen") == 1
    # The run did not get to its save, so the earlier one is still there.
    assert _saved(store) == before


def test_an_explicit_resume_restores_every_finished_task(store):
    _save(store, ["completed", "failed", "completed"])
    seen = _arun(_team(3), resume_session="job", auto_save="job")
    assert seen == [("completed", "old t0"), ("not started", None), ("completed", "old t2")]


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("declared", [False, True])
def test_a_run_that_is_cut_off_keeps_its_finished_tasks(store, monkeypatch, declared, parallel):
    from praisonaiagents import Agent

    ran, cut = [], ["t2"]

    def chat(self, prompt, *args, **kwargs):
        name = next(n for n in ("t0", "t1", "t2") if f"[{n}]" in prompt)
        ran.append(name)
        if name in cut:
            raise InterruptedError("cut off")  # leaves the run before the save at its end
        self.chat_history.append({"role": "assistant", "content": f"{name} done"})
        return f"{name} done"

    async def achat(self, prompt, *args, **kwargs):
        return chat(self, prompt)

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr(Agent, "achat", achat)
    build = PraisonAIAdapter._build_team  # shared memory would ask for embeddings
    monkeypatch.setattr(PraisonAIAdapter, "_build_team", lambda self, *args, **kwargs: build(self, *args))
    config = {"roles": {f"r{i}": {
        "role": f"r{i}", "goal": "g", "backstory": "b",
        "tasks": {f"t{i}": {"description": f"[t{i}]", "expected_output": "text",
                            "async_execution": parallel and i < 2}},
    } for i in range(3)}}

    def run(**cli_config):
        return PraisonAIAdapter().run(
            config, [{"model": "gpt-4o-mini"}], "topic", cli_config={"auto_save": "job", **cli_config})

    with pytest.raises(InterruptedError):
        run()
    saved = _saved(store)
    assert [task["status"] for task in saved["tasks"].values()][:2] == ["completed"] * 2
    assert saved["state"][HISTORY]["r1"] == [{"role": "assistant", "content": "t1 done"}]

    ran.clear()
    cut.clear()
    assert "t2 done" in run(resume_session="job", declared_session=declared)
    assert ran == ["t2"]


def test_an_edited_task_list_after_a_finished_run_is_not_a_mismatch(store, caplog):
    _save(store, ["completed", "completed"])
    team = _team(3, description="Now do {}")
    with caplog.at_level(logging.WARNING):
        assert PraisonAIAdapter._restore_declared_session(team, "job")
    assert "different task set" not in caplog.text
    assert team.get_state("seen") == 1


def test_a_missing_session_is_not_created(store):
    assert not PraisonAIAdapter._restore_declared_session(_team(1), "missing")
    assert not store.session_exists("missing")


def _rehydrate(current, saved):
    agent = SimpleNamespace(display_name="a", chat_history=current)
    team = SimpleNamespace(agents=[agent], get_state={HISTORY: {"a": saved}}.get)
    PraisonAIAdapter._rehydrate_team_chat_history(team)
    return agent.chat_history


def _turn(answer, question="same question"):
    return [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]


TOOL_TURNS = [
    {"role": "user", "content": [{"type": "text", "text": "look"}]},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
    {"role": "tool", "content": "ok", "tool_call_id": "1"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "2"}]},
    {"role": "tool", "content": "ok", "tool_call_id": "2"},
]


@pytest.mark.parametrize("saved", [_turn("1") + _turn("2") + _turn("2"), TOOL_TURNS])
def test_every_saved_message_is_restored_once(saved):
    assert _rehydrate([], saved) == saved
    assert _rehydrate(copy.deepcopy(saved), saved) == saved  # already there
    assert _rehydrate(copy.deepcopy(saved[:2]), saved) == saved  # partly there
    longer = saved + _turn("3")
    assert _rehydrate(copy.deepcopy(longer), saved) == longer


def test_restored_messages_are_copies():
    saved = _turn("1")
    _rehydrate([], saved)[0]["content"] = "changed"
    assert saved == _turn("1")


def test_other_adapters_say_that_finished_tasks_may_be_skipped(caplog):
    class Adapter(BaseFrameworkAdapter):
        name = "other"
        SUPPORTS_SESSION_CONTINUITY = True

    generator = AgentsGenerator.__new__(AgentsGenerator)
    generator.logger = logging.getLogger("test.declared")
    generator.cli_config = {"resume_session": "job", "declared_session": True}
    with caplog.at_level(logging.WARNING):
        generator._validate_adapter_cli_capabilities(PraisonAIAdapter())
        assert not caplog.records
        generator._validate_adapter_cli_capabilities(Adapter.__new__(Adapter))
    assert "may be skipped" in caplog.text


@pytest.mark.parametrize("async_hook", [False, True])
def test_task_checkpoints_keep_the_existing_completion_hook(store, async_hook):
    team = _team(1)
    task = next(iter(team.tasks.values()))
    task.status = "completed"
    task.result = "done"
    calls = []

    def record(task, task_output):
        saved = next(iter(_saved(store)["tasks"].values()))
        calls.append((task.name, task_output, saved["status"]))

    async def record_async(task, task_output):
        record(task, task_output)

    team.on_task_complete = record_async if async_hook else record
    PraisonAIAdapter._save_after_each_task(team, "job")
    asyncio.run(team._arun_task_complete_hook(task, "done"))

    assert calls == [("t0", "done", "completed")]
