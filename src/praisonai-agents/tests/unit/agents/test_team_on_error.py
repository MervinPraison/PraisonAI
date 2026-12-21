"""Regression tests for AgentTeam Task.on_error / skip_on_failure handling (#7816 Gap 2)."""

import asyncio

import pytest
from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents.errors import BudgetExceededError, LLMError, ToolExecutionError


def _patch_fake_chat(monkeypatch, calls, fail_names=()):
    def fake_chat(self, prompt, *args, **kwargs):
        calls.append(self.name)
        return None if self.name in fail_names else f"OUT-{self.name}"

    async def fake_achat(self, prompt, *args, **kwargs):
        return fake_chat(self, prompt, *args, **kwargs)

    monkeypatch.setattr(Agent, "chat", fake_chat)
    monkeypatch.setattr(Agent, "achat", fake_achat)


def _run(team, entry, **kwargs):
    if entry == "astart":
        return asyncio.run(team.astart(**kwargs))
    return team.start(**kwargs)


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize(
    ("on_error", "skip_on_failure"),
    [("continue", True), ("continue", False), ("stop", True)],
)
def test_on_error_continue_retries_raising_handler_and_continues(
    monkeypatch, entry, on_error, skip_on_failure
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    calls = []
    _patch_fake_chat(monkeypatch, calls)

    def boom(ctx):
        calls.append("handler")
        raise ConnectionError("enrichment API down")

    steady = Agent(name="steady", instructions="s", output="silent")
    t1 = Task(
        name="enrich",
        description="enrich",
        expected_output="x",
        handler=boom,
        on_error=on_error,
        skip_on_failure=skip_on_failure,
        max_retries=3,
        retry_delay=0,
        async_execution=(entry == "astart"),
    )
    t2 = Task(
        name="report",
        description="report",
        expected_output="x",
        agent=steady,
    )

    team = AgentTeam(agents=[steady], tasks=[t1, t2], output="silent")
    result = _run(team, entry)

    assert calls == ["handler", "handler", "handler", "steady"]
    assert t1.status == "failed"
    assert isinstance(getattr(t1, "_last_error", None), ConnectionError)
    assert t2.status == "completed"
    assert result == "OUT-steady"


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("return_dict", [True, False])
def test_on_error_stop_halts_team_after_failed_task(monkeypatch, entry, return_dict):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    calls = []
    _patch_fake_chat(monkeypatch, calls, fail_names=("dud",))

    gather = Agent(name="gather", instructions="gather", output="silent")
    dud = Agent(name="dud", instructions="dud", output="silent")
    publish = Agent(name="publish", instructions="publish", output="silent")

    t0 = Task(name="gather", description="gather", expected_output="x", agent=gather)
    t1 = Task(
        name="compliance_check",
        description="check",
        expected_output="x",
        agent=dud,
        on_error="stop",
        max_retries=1,
        retry_delay=0,
        async_execution=(entry == "astart"),
    )
    t2 = Task(
        name="publish",
        description="publish",
        expected_output="x",
        agent=publish,
        context=[t0],
    )

    team = AgentTeam(agents=[gather, dud, publish], tasks=[t0, t1, t2], output="silent")
    result = _run(team, entry, return_dict=return_dict)

    assert calls == ["gather", "dud"]
    assert t0.status == "completed"
    assert t1.status == "failed"
    assert t2.status == "not started"
    assert isinstance(result, dict)
    assert result["task_status"][t1.id] == "failed"
    assert result["task_status"][t2.id] == "not started"


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_on_error_stop_retries_raising_handler_then_stops_team(monkeypatch, entry):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")
    calls = []
    _patch_fake_chat(monkeypatch, calls)

    def boom(ctx):
        calls.append("boom")
        raise RuntimeError("upstream 503")

    after = Agent(name="after", instructions="after", output="silent")
    t1 = Task(
        name="gate",
        description="gate",
        expected_output="x",
        handler=boom,
        on_error="stop",
        max_retries=2,
        retry_delay=0,
        async_execution=(entry == "astart"),
    )
    t2 = Task(
        name="publish",
        description="publish",
        expected_output="x",
        agent=after,
    )

    team = AgentTeam(agents=[after], tasks=[t1, t2], output="silent")
    result = _run(team, entry, return_dict=True)

    assert calls == ["boom", "boom"]
    assert t1.status == "failed"
    assert isinstance(getattr(t1, "_last_error", None), RuntimeError)
    assert t2.status != "completed"
    assert result["task_status"][t1.id] == "failed"
    assert result["task_status"][t2.id] != "completed"


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_budget_exceeded_error_propagates_even_with_on_error_continue(monkeypatch, entry):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-offline")

    def over_budget(ctx):
        raise BudgetExceededError("budget exhausted")

    dummy = Agent(name="dummy", instructions="d", output="silent")
    t1 = Task(
        name="expensive",
        description="expensive",
        expected_output="x",
        handler=over_budget,
        on_error="continue",
        skip_on_failure=True,
        max_retries=3,
        retry_delay=0,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(agents=[dummy], tasks=[t1], output="silent")
    with pytest.raises(BudgetExceededError):
        _run(team, entry)


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_default_team_failure_preserves_the_provider_error(monkeypatch, tmp_path, entry):
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    error = LLMError("Provider model unavailable")
    attempts = []

    def fail(ctx):
        attempts.append(ctx)
        raise error

    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    task = Task(
        name="report", description="Read fixture", expected_output="report",
        handler=fail, max_retries=3, retry_delay=0,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    with pytest.raises(LLMError) as caught:
        _run(team, entry)
    assert caught.value is error
    assert len(attempts) == 1


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("error", [InterruptedError("cancelled"), ToolExecutionError("terminal", is_retryable=False)])
def test_cancelled_or_terminal_task_is_not_replayed(monkeypatch, tmp_path, entry, error):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    attempts = []

    def fail(ctx):
        attempts.append(ctx)
        raise error

    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    task = Task(
        name="report", description="Read fixture", expected_output="report",
        handler=fail, max_retries=3, retry_delay=0,
        async_execution=(entry == "astart"),
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")
    with pytest.raises(type(error)) as caught:
        _run(team, entry)
    assert caught.value is error
    assert len(attempts) == 1


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_graceful_dependent_does_not_release_unrelated_tasks(monkeypatch, tmp_path, entry):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    seen = []

    def fail(ctx):
        raise RuntimeError("first task failed")

    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    first = Task(name="first", description="First", handler=fail, retry_delay=0, max_retries=0)
    unrelated = Task(
        name="other", description="Unrelated", context=["independent input"],
        handler=lambda ctx: seen.append("unrelated") or "done",
    )
    graceful = Task(
        name="graceful", description="Recover", context=[first], on_error="continue",
        handler=lambda ctx: seen.append("graceful") or "done",
    )
    team = AgentTeam(agents=[agent], tasks=[first, unrelated, graceful], output="silent")
    output = _run(team, entry)
    assert isinstance(output, dict)
    assert seen == ["graceful"]
    assert first.status == "failed"
    assert unrelated.status == "not started"


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("approved", [False, True])
def test_guardrail_publishes_only_accepted_handler_output(monkeypatch, tmp_path, entry, approved):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    observed = []
    first = Task(
        name="first", description="First", handler=lambda ctx: "candidate",
        output_variable="reviewed",
        guardrail=lambda output: (approved, output if approved else "needs correction"),
        on_error="continue", max_retries=0, retry_delay=0,
        async_execution=(entry == "astart"),
    )
    second = Task(
        name="second", description="Next",
        handler=lambda ctx: observed.append(ctx.variables.get("reviewed")) or "DONE",
    )
    team = AgentTeam(agents=[agent], tasks=[first, second], output="silent")
    _run(team, entry)
    assert first.status == ("completed" if approved else "failed")
    assert second.status == "completed"
    assert observed == (["candidate"] if approved else [None])


@pytest.mark.asyncio
async def test_parallel_stops_preserve_late_graceful_dependents(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    second_started = asyncio.Event()
    first_failing = asyncio.Event()
    observed = []

    async def fail_first(ctx):
        await second_started.wait()
        first_failing.set()
        raise RuntimeError("First task failed")

    async def fail_second(ctx):
        second_started.set()
        await first_failing.wait()
        raise RuntimeError("Second task failed")

    first = Task(
        name="first", description="First", handler=fail_first,
        async_execution=True, max_retries=0, retry_delay=0,
    )
    second = Task(
        name="second", description="Second", handler=fail_second,
        async_execution=True, max_retries=0, retry_delay=0,
    )
    recovery = Task(
        name="recovery", description="Recover", context=[second], on_error="continue",
        handler=lambda ctx: observed.append("recovered") or "DONE",
    )
    team = AgentTeam(agents=[agent], tasks=[first, second, recovery], output="silent")
    await asyncio.wait_for(team.astart(), timeout=5)
    assert first.status == second.status == "failed"
    assert recovery.status == "completed"
    assert observed == ["recovered"]


def test_independent_failures_keep_each_graceful_dependent(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    first = Task(name="first", description="First")
    second = Task(name="second", description="Second")
    recovery_one = Task(
        name="recover_one", description="Recover first", context=[first], on_error="continue",
    )
    recovery_two = Task(
        name="recover_two", description="Recover second", context=[second], on_error="continue",
    )
    team = AgentTeam(agents=[agent], tasks=[first, second, recovery_one, recovery_two], output="silent")
    first.status = "failed"
    second.status = "failed"
    team._enforce_on_error(0, first)
    team._enforce_on_error(1, second)
    assert team._graceful_after_stop == {2, 3}


@pytest.mark.parametrize("entry", ["run_task", "arun_task"])
def test_direct_task_call_keeps_graceful_dependency_state(monkeypatch, tmp_path, entry):
    import asyncio

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def fail(ctx):
        raise RuntimeError("direct task failed")

    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    first = Task(name="first", description="First", handler=fail, retry_delay=0, max_retries=0)
    recovery = Task(
        name="recovery", description="Recover", context=[first], on_error="continue",
        handler=lambda ctx: "done",
    )
    team = AgentTeam(agents=[agent], tasks=[first, recovery], output="silent")
    run = getattr(team, entry)
    if entry == "arun_task":
        asyncio.run(run(0))
    else:
        run(0)
    assert first.status == "failed"
    assert recovery.status == "not started"


@pytest.mark.parametrize("entry", ["start", "astart"])
def test_continue_allows_later_tasks_without_replaying_provider_error(monkeypatch, tmp_path, entry):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    calls = []

    def fail(ctx):
        calls.append(ctx)
        raise LLMError("provider failure")

    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    first = Task(
        name="first", description="First", handler=fail,
        max_retries=3, retry_delay=0, on_error="continue",
        async_execution=(entry == "astart"),
    )
    second = Task(name="second", description="Next", handler=lambda ctx: "DONE")
    team = AgentTeam(agents=[agent], tasks=[first, second], output="silent")
    _run(team, entry)
    assert len(calls) == 1
    assert first.status == "failed"
    assert second.status == "completed"


@pytest.mark.parametrize("entry", ["start", "astart"])
@pytest.mark.parametrize("approved", [False, True])
def test_workflow_uses_only_accepted_decisions(monkeypatch, tmp_path, entry, approved):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    prompts = []
    branches = []
    agent = Agent(name="reporter", instructions="Read fixture", output="silent")

    def collect_prompt(self, prompt, *args, **kwargs):
        prompts.append(prompt)
        return "DONE"

    monkeypatch.setattr(Agent, "chat", collect_prompt)
    first = Task(
        name="gate", description="Check the draft", handler=lambda ctx: "publish",
        when="{{previous_output}} contains publish", then_task="approved", else_task="fallback",
        is_start=True, on_error="continue", max_retries=0,
        guardrail=lambda output: (approved, output if approved else "cannot publish"),
        rerun=False,
    )
    fallback = Task(
        name="fallback", description="Review next steps", agent=agent,
        context=[first], on_error="continue", rerun=False,
    )
    publish = Task(
        name="approved", description="Publish", rerun=False,
        handler=lambda ctx: branches.append("published") or "done",
    )
    team = AgentTeam(agents=[agent], tasks=[first, fallback, publish], process="workflow", output="silent")

    _run(team, entry)

    if approved:
        assert branches == ["published"]
        assert not prompts
    else:
        assert fallback.status == "completed"
        assert len(prompts) == 1
        assert "publish" not in prompts[0]
        assert first.validation_feedback["rejected_output"] == "publish"


@pytest.mark.parametrize("async_execution", [False, True])
@pytest.mark.parametrize("lifecycle", ["repeat", "batch", "restore"])
def test_rejected_draft_does_not_leak_between_inputs(monkeypatch, tmp_path, async_execution, lifecycle):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    prompts = []
    rejected = "Rejected draft from only the first input"

    def chat(self, prompt, *args, **kwargs):
        prompts.append(prompt)
        return rejected if len(prompts) == 1 else "Accepted draft"

    async def achat(self, prompt, *args, **kwargs):
        return chat(self, prompt, *args, **kwargs)

    monkeypatch.setattr(Agent, "chat", chat)
    monkeypatch.setattr(Agent, "achat", achat)
    agent = Agent(name="reporter", instructions="Read fixture", output="silent")
    task = Task(
        name="draft", description="Draft {{name}}", agent=agent,
        guardrail=lambda output: (False, "first draft rejected") if output.raw == rejected else (True, output),
        on_error="continue", max_retries=0, async_execution=async_execution,
    )
    team = AgentTeam(agents=[agent], tasks=[task], output="silent")

    if lifecycle == "batch":
        inputs = [{"name": "first input"}, {"name": "second input"}]
        if async_execution:
            asyncio.run(team.astart_for_each(inputs))
        else:
            team.start_for_each(inputs)
        assert task.validation_feedback is None
    else:
        entry = "astart" if async_execution else "start"
        snapshot = team._serialisable_task_state()
        _run(team, entry, content="first input")
        assert task.validation_feedback["rejected_output"] == rejected
        if lifecycle == "restore":
            assert team._restore_serialised_task_state(snapshot) == 1
        _run(team, entry, content="second input")

    assert len(prompts) == 2
    assert "second input" in prompts[1]
    assert rejected not in prompts[1]
    assert "first draft rejected" not in prompts[1]
