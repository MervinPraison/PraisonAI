"""Issue #7339: process="workflow" runs every branch that ``next_tasks`` names."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task


@pytest.fixture
def run(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    def run(is_async, *specs):
        """Run tasks given as (name, options); return the result and {name: prompt} in run order."""
        prompts = {}

        def reply(prompt, *args, **kwargs):
            name = next(n for n, _ in specs if f"[{n}]" in prompt)
            assert name not in prompts, f"{name} ran twice"
            prompts[name] = prompt
            if dict(specs)[name].get("task_type") == "decision":
                return '{"response": "r", "decision": "ok"}'
            return f"<{name} result>"

        async def areply(prompt, *args, **kwargs):
            return reply(prompt)

        agent = Agent(name="A", instructions="x", llm="gpt-4o-mini", output="silent", rules=False)
        agent.chat, agent.achat = reply, areply
        tasks = {}
        for name, options in specs:
            context = [tasks[n] for n in options.get("context", ())]
            tasks[name] = Task(name=name, description=f"[{name}]", agent=agent, **{**options, "context": context})
        team = AgentTeam(agents=[agent], tasks=list(tasks.values()), process="workflow", output="silent")
        result = asyncio.run(team.astart()) if is_async else team.start()
        assert {task.status for task in tasks.values()} == {"completed"}
        return result, prompts

    return run


@pytest.mark.parametrize("is_async", [False, True])
def test_join_runs_once_after_every_branch(run, is_async):
    result, prompts = run(
        is_async,
        ("start", {"is_start": True, "next_tasks": ["left", "right"]}),
        ("left", {"next_tasks": ["left2"]}),
        ("left2", {"next_tasks": ["join"]}),
        ("right", {"next_tasks": ["join"]}),
        ("join", {"context": ["left2", "right"]}),
    )
    assert list(prompts) == ["start", "left", "left2", "right", "join"]
    assert result == "<join result>"
    # Each output reaches the join once.
    assert prompts["join"].count("<left2 result>") == 1
    assert prompts["join"].count("<right result>") == 1


@pytest.mark.parametrize("is_async", [False, True])
def test_branches_without_a_join_all_run(run, is_async):
    _, prompts = run(
        is_async,
        ("start", {"is_start": True, "next_tasks": ["one", "two", "three"]}),
        ("one", {}), ("two", {}), ("three", {}),
    )
    assert list(prompts) == ["start", "one", "two", "three"]


@pytest.mark.parametrize("is_async", [False, True])
def test_a_later_name_that_leads_back_is_not_a_branch(run, is_async):
    _, prompts = run(
        is_async,
        ("draft", {"is_start": True, "next_tasks": ["review"]}),
        ("review", {"next_tasks": ["publish", "draft"]}),
        ("publish", {}),
    )
    assert list(prompts) == ["draft", "review", "publish"]


@pytest.mark.parametrize("is_async", [False, True])
def test_a_decision_in_one_branch_waits_for_the_other_branch(run, is_async):
    _, prompts = run(
        is_async,
        ("start", {"is_start": True, "next_tasks": ["check", "other"]}),
        ("check", {"task_type": "decision", "condition": {"ok": ["join"]}}),
        ("other", {"next_tasks": ["join"]}),
        ("join", {}),
    )
    assert list(prompts) == ["start", "check", "other", "join"]


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("specs, order", [
    pytest.param([
        ("start", {"is_start": True, "next_tasks": ["left", "right"]}),
        ("left", {"next_tasks": ["join"]}),
        ("right", {"next_tasks": ["leaf", "late"]}),
        ("leaf", {}),
        ("late", {"next_tasks": ["join"]}),
        ("join", {}),
    ], ["start", "left", "right", "leaf", "late", "join"], id="fork in a branch"),
    pytest.param([
        ("start", {"is_start": True, "next_tasks": ["left", "right"]}),
        ("left", {"next_tasks": ["join"]}),
        ("right", {"then_task": "late", "else_task": "late"}),
        ("late", {"next_tasks": ["join"]}),
        ("join", {}),
    ], ["start", "left", "right", "late", "join"], id="when routing in a branch"),
    pytest.param([
        ("start", {"is_start": True, "next_tasks": ["draft", "check"]}),
        ("draft", {"next_tasks": ["check"]}),
        ("check", {"task_type": "decision", "condition": {"retry": ["draft"], "ok": ["publish"]}}),
        ("publish", {}),
    ], ["start", "draft", "check", "publish"], id="fork into a retry loop"),
    pytest.param([
        ("start", {"is_start": True, "next_tasks": ["check", "draft"]}),
        ("draft", {"next_tasks": ["check"]}),
        ("check", {"task_type": "decision", "condition": {"retry": ["draft"], "ok": ["publish"]}}),
        ("publish", {}),
    ], ["start", "draft", "check", "publish"], id="fork into a retry loop, check first"),
])
def test_a_join_waits_for_every_branch_that_can_reach_it(run, is_async, specs, order):
    _, prompts = run(is_async, *specs)
    assert list(prompts) == order


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("other, order", [
    ({}, ["start", "sum", "other"]),
    ({"next_tasks": ["sum"]}, ["start", "other", "sum"]),
])
def test_a_loop_in_a_branch_follows_its_condition(monkeypatch, tmp_path, is_async, other, order):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rows.csv").write_text("one\ntwo\n")
    agent, ran = Agent(name="A", instructions="x", llm="gpt-4o-mini", output="silent", rules=False), []
    agent.chat = lambda prompt, *a, **k: "ok"

    async def achat(prompt, *args, **kwargs):
        return "ok"

    agent.achat = achat

    def task(name, **options):
        return Task(name=name, description=name, agent=agent, on_task_complete=lambda out: ran.append(name), **options)

    tasks = [
        task("start", is_start=True, next_tasks=["rows", "other"]),
        Task(name="rows", description="row", agent=agent, task_type="loop", input_file="rows.csv",
             condition={"done": ["sum"]}),
        task("sum"),
        task("other", **other),
    ]
    team = AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent")
    asyncio.run(team.astart()) if is_async else team.start()
    assert ran == order
    assert [t.status for t in team.tasks.values() if t.name.startswith("rows_")] == ["completed"] * 2


@pytest.mark.parametrize("is_async", [False, True])
def test_two_tasks_with_one_name_both_run(monkeypatch, tmp_path, caplog, is_async):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)
    agent, prompts = Agent(name="A", instructions="x", llm="gpt-4o-mini", output="silent", rules=False), []
    agent.chat = lambda prompt, *a, **k: prompts.append(prompt) or "ok"

    async def achat(prompt, *args, **kwargs):
        return agent.chat(prompt)

    agent.achat = achat
    tasks = [Task(name="same", description=f"[{d}]", agent=agent) for d in "abc"]
    with caplog.at_level("WARNING"):
        team = AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent")
    asyncio.run(team.astart()) if is_async else team.start()

    assert [next(d for d in "abc" if f"[{d}]" in prompt) for prompt in prompts] == ["a", "b", "c"]
    assert [task.name for task in tasks] == ["same", "same (2)", "same (3)"]
    assert "Give each task its own name" in caplog.text
