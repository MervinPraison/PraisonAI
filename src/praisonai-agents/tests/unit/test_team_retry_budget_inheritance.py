"""Public-entry regressions for issue6903 part3; no provider or network."""
import asyncio

import pytest

from praisonaiagents import AgentTeam, Task
from praisonaiagents.config.feature_configs import MultiAgentExecutionConfig


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("validation", ["guardrail", "processing_error", "human"])
@pytest.mark.parametrize("execution", ["agent", "handler"])
@pytest.mark.parametrize("recover", [False, True])
def test_validation_exhaustion_marks_failed_but_final_success_completes(
    tmp_path, monkeypatch, mode, validation, execution, recover
):
    from types import SimpleNamespace
    from praisonaiagents import Agent
    from praisonaiagents.approval import ApprovalDecision, get_approval_registry

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    attempts = []
    observed_states = []

    def work(*args, **kwargs):
        attempts.append(1)
        return "draft"

    async def async_work(*args, **kwargs):
        return work()

    agent = Agent(name="fixture", instructions="Return a draft", llm="gpt-4o-mini")
    monkeypatch.setattr(agent, "chat", work)
    monkeypatch.setattr(agent, "achat", async_work)

    def accepts(output):
        observed_states.append(task.status)
        return (True, output) if recover and len(attempts) == 2 else (False, "rejected")

    task = Task(name="work", description="Return a draft",
                agent=agent if execution == "agent" else None,
                handler=work if execution == "handler" else None, max_retries=2 if recover else 0,
                async_execution=(mode == "async"), human_input=(validation == "human"),
                guardrail=None if validation == "human" else accepts)
    if validation == "processing_error":
        original = task._process_guardrail

        def process(output):
            observed_states.append(task.status)
            if not recover or len(attempts) == 1:
                raise ValueError("guardrail processing failed")
            return original(output)

        monkeypatch.setattr(task, "_process_guardrail", process)
    if validation == "human":
        def decide(request):
            observed_states.append(task.status)
            return ApprovalDecision(approved=recover and len(attempts) == 2, reason="rejected")

        backend = SimpleNamespace(request_approval_sync=decide)
        monkeypatch.setattr(get_approval_registry(), "_global_backend", backend)
    team = AgentTeam(agents=[agent] if execution == "agent" else [], tasks=[task], output="silent")

    def run():
        return team.start() if mode == "sync" else asyncio.run(team.astart())

    if recover:
        run()
        assert task.status == "completed"
    else:
        with pytest.raises(Exception, match="rejected|guardrail"):
            run()
        assert task.status == "failed"
    assert len(attempts) == (2 if recover else 1)
    assert task.retry_count == (1 if recover else 0)
    assert set(observed_states) == {"in progress" if execution == "agent" else "completed"}


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget", [0, 1, 2])
def test_retry_delay_only_between_scheduled_attempts(tmp_path, monkeypatch, mode, budget):
    import praisonaiagents.agents.agents as agents_module

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    attempts = []
    sync_waits = []
    async_waits = []

    async def async_wait(delay):
        async_waits.append(delay)

    monkeypatch.setattr(agents_module.time, "sleep", sync_waits.append)
    monkeypatch.setattr(agents_module.asyncio, "sleep", async_wait)
    task = Task(name="work", handler=lambda context: attempts.append(1) or "",
                max_retries=budget, retry_delay=20, async_execution=(mode == "async"))
    team = AgentTeam(agents=[], tasks=[task], output="silent")
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())

    assert len(attempts) == max(1, budget)
    expected = [20 * (2 ** attempt) for attempt in range(max(0, budget - 1))]
    assert sync_waits == (expected if mode == "sync" else [])
    assert async_waits == (expected if mode == "async" else [])
    assert task.status == "failed"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("task_budget,team_budget,output,want_calls", [
    (0, 2, "DONE", 1),
    (None, 0, "", 1),
    (None, 4, "", 4),
    (2, 8, "", 2),
    (3, 10, "", 3),
])
def test_retry_budget_preserves_positive_attempt_caps(
    tmp_path, monkeypatch, mode, task_budget, team_budget, output, want_calls
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def work(context):
        calls.append(context)
        return output

    kwargs = {} if task_budget is None else {"max_retries": task_budget}
    task = Task(name="work", handler=work, **kwargs)
    task.retry_delay = 0
    team = AgentTeam(
        agents=[], tasks=[task], output="silent",
        execution=MultiAgentExecutionConfig(max_retries=team_budget),
    )
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())

    assert len(calls) == want_calls
    assert task.status == ("completed" if output else "failed")


@pytest.mark.parametrize("budget,want_calls", [(0, 1), (2, 2), (3, 3)])
def test_mutating_task_budget_overrides_team_budget(tmp_path, monkeypatch, budget, want_calls):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def work(context):
        calls.append(1)
        return ""

    task = Task(name="work", handler=work)
    task.max_retries = budget
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=9))
    team.start()
    assert len(calls) == want_calls
    assert task.to_dict()["max_retries"] == budget


def test_serialized_omitted_budget_preserves_legacy_default(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    original = Task(description="Retry the work")
    assert original.max_retries == 3
    assert original.to_dict()["max_retries"] == 3
    calls = []

    def work(context):
        calls.append(1)
        return ""

    task = Task(name="work", handler=work,
                max_retries=original.to_dict()["max_retries"])
    task.retry_delay = 0
    AgentTeam(agents=[], tasks=[task], output="silent",
              execution=MultiAgentExecutionConfig(max_retries=4)).start()
    assert len(calls) == 3


def test_explicit_default_budget_overrides_task_execution_config(tmp_path, monkeypatch):
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    task = Task(description="work", max_retries=3,
                execution=TaskExecutionConfig(max_retries=10))
    assert task.max_retries == 3
    assert task.to_dict()["max_retries"] == 3
    task.max_retries = None
    assert task.max_retries == 3
    assert task.to_dict()["max_retries"] == 3


def test_task_execution_config_preserves_public_serialized_integer_default():
    from dataclasses import asdict
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    config = TaskExecutionConfig(async_exec=True)
    assert type(config.max_retries) is int
    assert config.max_retries == 3
    assert config.to_dict()["max_retries"] == 3
    assert asdict(config)["max_retries"] == 3


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("value,want_calls", [(None, 1), (3, 3), (0, 1)])
def test_mutating_execution_config_budget_tracks_omission(
    tmp_path, monkeypatch, mode, value, want_calls
):
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    config = TaskExecutionConfig(async_exec=True, max_retries=8)
    config.max_retries = value
    assert config.max_retries == value
    assert config.to_dict()["max_retries"] == config.max_retries
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "", execution=config)
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=0))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == want_calls


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("config_budget,as_dict,team_budget,want_calls", [
    (None, False, 0, 3),
    (None, True, 0, 1),
    (3, True, 0, 3),
    (None, "serialized", 0, 3),
    (0, False, 5, 1),
    (3, False, 0, 3),
])
def test_unrelated_task_execution_config_preserves_inheritance(
    tmp_path, monkeypatch, mode, config_budget, as_dict, team_budget, want_calls
):
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    kwargs = {} if config_budget is None else {"max_retries": config_budget}
    config = TaskExecutionConfig(async_exec=True, **kwargs)
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                execution=(config.to_dict() if as_dict == "serialized" else
                           {"async_exec": True, **kwargs} if as_dict else config))
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=team_budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == want_calls


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget", [0, 1])
def test_workflow_fallback_selects_pending_path_with_no_retries(
    tmp_path, monkeypatch, mode, budget
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []

    def handler(name):
        def work(context):
            calls.append(name)
            return "DONE"
        return work

    tasks = [
        Task(name="a", description="work a", handler=handler("a"), is_start=True, next_tasks=["missing"]),
        Task(name="b", description="work b", handler=handler("b"), next_tasks=["c"]),
        Task(name="c", description="work c", handler=handler("c")),
    ]
    team = AgentTeam(agents=[], tasks=tasks, process="workflow", output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert calls == ["a", "b", "c"]
    assert all(task.status == "completed" for task in tasks)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("budget,team_budget", [(0, 5), (3, 0)])
def test_dictionary_execution_retry_budget_is_explicit(tmp_path, monkeypatch, mode, budget, team_budget):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    task = Task(name="work", description="work", handler=lambda context: calls.append(1) or "",
                execution={"max_retries": budget})
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=team_budget))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == max(1, budget)


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("settings", ["plain", "max_iter_dict", "max_iter_config"])
def test_unconfigured_retry_counts_match_main(tmp_path, monkeypatch, mode, settings):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    config = MultiAgentExecutionConfig()
    assert config.max_retries == config.to_dict()["max_retries"] == 5
    kwargs = ({} if settings == "plain" else
              {"execution": {"max_iter": 9}} if settings == "max_iter_dict" else
              {"execution": MultiAgentExecutionConfig(max_iter=9)})
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                async_execution=(mode == "async"))
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent", **kwargs)
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == 3  # Actual original-main baseline, including max_iter-only configs.
    assert task.status == "failed"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("copied", [False, True])
def test_materialized_execution_config_survives_dataclass_copy(tmp_path, monkeypatch, mode, copied):
    from dataclasses import replace, asdict
    from praisonaiagents.workflows.workflow_configs import TaskExecutionConfig
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    config = TaskExecutionConfig(async_exec=True)
    if copied:
        config = replace(config, quality_check=False)
    assert config.max_retries == config.to_dict()["max_retries"] == asdict(config)["max_retries"] == 3
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "", execution=config)
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent",
                     execution=MultiAgentExecutionConfig(max_retries=4))
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == 3


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("execution,want", [(MultiAgentExecutionConfig(max_retries=5), 3),
                                          ({"max_retries": 5}, 5)])
def test_default_valued_team_config_preserves_count_and_explicit_dict_disambiguates(
    tmp_path, monkeypatch, mode, execution, want
):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                async_execution=(mode == "async"))
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent", execution=execution)
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == want


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("preset,want", [("fast", 2), ("balanced", 5), ("thorough", 5), ("unlimited", 10)])
@pytest.mark.parametrize("override", [None, {"max_iter": 25}, {"max_retries": 2}])
def test_named_team_presets_preserve_their_retry_budget(tmp_path, monkeypatch, mode, preset, want, override):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                async_execution=(mode == "async"))
    task.retry_delay = 0
    execution = preset if override is None else [preset, override]
    team = AgentTeam(agents=[], tasks=[task], output="silent", execution=execution)
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    expected = override.get("max_retries", want) if override else want
    assert len(calls) == expected
    assert task.max_retries == 3  # Inheritance must not rewrite the public Task default.
    assert task.status == "failed"


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("preset", ["balanced", "thorough"])
@pytest.mark.parametrize("budget", [0, 2, 3])
def test_explicit_task_budget_still_overrides_named_team_preset(tmp_path, monkeypatch, mode, preset, budget):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    calls = []
    task = Task(name="work", handler=lambda context: calls.append(1) or "",
                max_retries=budget, async_execution=(mode == "async"))
    task.retry_delay = 0
    team = AgentTeam(agents=[], tasks=[task], output="silent", execution=preset)
    if mode == "sync":
        team.start()
    else:
        asyncio.run(team.astart())
    assert len(calls) == max(1, budget)
    assert task.max_retries == budget
