"""A workflow runs the branch that was chosen, and not the other ones."""

import asyncio
import copy
import json
import logging

import pytest

from praisonaiagents import Agent, AgentTeam, Task

GATE = {"when": "{{previous_output}} == high"}
ASYNC = {"async_execution": True}
GO_ON = {"on_error": "continue", "max_retries": 1}
BOOM = RuntimeError("boom")


@pytest.fixture(params=["start", "astart"])
def run(request, monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rows.csv").write_text("one\ntwo\n")

    def run(answers, content=None, tasks=None, session=None, **specs):
        """Run the tasks; return the team's result, the names in run order and {name: last prompt}."""
        ran, prompts, answers = [], {}, copy.deepcopy(answers)

        def chat(prompt, *args, **kwargs):
            name = next(n for n in specs if f"[{n}]" in prompt)
            ran.append(name)
            prompts[name] = prompt
            answer = answers.get(name, f"<{name} result>")
            answer = answer.pop(0) if isinstance(answer, list) else answer
            if isinstance(answer, Exception):
                raise answer
            return answer

        async def achat(prompt, *args, **kwargs):
            return chat(prompt)

        agent = Agent(name="A", instructions="x", model="gpt-4o-mini", output="silent", rules=False)
        agent.chat, agent.achat = chat, achat
        tasks = [] if tasks is None else tasks
        tasks[:] = tasks or [Task(name=n, description=f"[{n}]", **options) for n, options in specs.items()]
        for task in tasks:
            task.agent = agent
        team = AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent")
        if session:
            team.restore_session_state(session)
        result = team.start(content) if request.param == "start" else asyncio.run(team.astart(content))
        if session:
            assert team.save_session_state(session)
        return result, ran, prompts

    return run


def decide(**condition):
    return {"task_type": "decision", "condition": condition}


def decision(value):
    return json.dumps({"response": "r", "decision": value})


REVIEW = decide(yes=["publish"], no=["reject"])


@pytest.mark.parametrize("options", [{}, ASYNC])
@pytest.mark.parametrize("choice, chosen", [("yes", "publish"), ("no", "reject")])
def test_only_the_chosen_decision_branch_runs(run, choice, chosen, options):
    result, ran, prompts = run(
        {"review": decision(choice)}, review={**REVIEW, **options}, publish={}, reject={})
    assert ran == ["review", chosen]
    assert decision(choice) in prompts[chosen]
    assert result == f"<{chosen} result>"


@pytest.mark.parametrize("answer, chosen", [("high", "publish"), ("low", "revise")])
def test_only_the_when_branch_runs(run, answer, chosen):
    gate = {**GATE, "then_task": "publish", "else_task": "revise"}
    assert run({"gate": answer}, draft={}, gate=gate, publish={}, revise={})[1] == ["draft", "gate", chosen]


@pytest.mark.parametrize("options", [{}, ASYNC, {"retain_full_context": False}, {"context": ["my notes"]}])
@pytest.mark.parametrize("choice", ["one", "three"])
def test_a_task_after_the_branches_gets_the_result_of_the_chosen_one(run, choice, options):
    review = decide(one=["one"], two=["two"], three=["three"])
    branch = {k: v for k, v in options.items() if k == "async_execution"}
    result, ran, prompts = run(
        {"review": decision(choice)}, review=review, one=branch, two=branch, three=branch, archive=options)
    assert ran == ["review", choice, "archive"]
    assert f"<{choice} result>" in prompts["archive"] and decision(choice) not in prompts["archive"]
    assert result == "<archive result>"


def test_a_branch_with_its_own_context_gets_the_decision_too(run):
    _, _, prompts = run({"review": decision("no")}, review=REVIEW, publish={}, reject={"context": ["my notes"]})
    assert "my notes" in prompts["reject"] and decision("no") in prompts["reject"]


def test_a_false_when_without_else_goes_on_after_the_branch(run):
    _, ran, _ = run({"gate": "low"}, gate={**GATE, "then_task": "publish"}, publish={}, archive={})
    assert ran == ["gate", "archive"]


@pytest.mark.parametrize("gate, answers", [
    (decide(yes=["publish"], no=["write"]), [decision("no"), decision("yes")]),
    ({**GATE, "then_task": "publish", "else_task": "write"}, ["low", "high"]),
])
def test_a_choice_of_an_earlier_task_repeats_it(run, gate, answers):
    _, ran, _ = run({"gate": answers}, outline={}, write={}, gate=gate, publish={})
    assert ran == ["outline", "write", "gate", "write", "gate", "publish"]


def test_a_branch_after_a_loop_gets_the_revised_text(run):
    review = decide(yes=["publish"], no=["revise"])
    _, ran, prompts = run(
        {"review": [decision("no"), decision("yes")]}, draft={}, review=review, revise={"then_task": "review"},
        publish={}, mail={})
    assert ran == ["draft", "review", "revise", "review", "publish", "mail"]
    assert "<revise result>" in prompts["publish"] and decision("yes") in prompts["publish"]


@pytest.mark.parametrize("target, links", [
    ("exit", {}), ([], {}), ("publsh", {}),
    ("publsh", {"next_tasks": ["publish"]}), ([""], {"next_tasks": ["publish"]}),
])
def test_a_choice_of_no_task_ends_the_run(run, caplog, target, links):
    review = {**decide(yes=["publish"], no=target), **links}
    with caplog.at_level(logging.WARNING):
        result, ran, _ = run({"review": decision("no")}, review=review, publish={}, archive={}, mail={})
    assert ran == ["review"]
    assert list(result["task_status"].values())[1:] == ["not started"] * 3
    assert ("no task has that name" in caplog.text) is (target == "publsh" and not links)


def test_a_loop_at_the_end_starts_no_branch(run):
    _, ran, _ = run(
        {"review": decision("yes")}, review=REVIEW, publish={}, reject={},
        rows={"task_type": "loop", "input_file": "rows.csv"})
    assert ran[:2] == ["review", "publish"] and set(ran[2:]) == {"rows"}


@pytest.mark.parametrize("draft, options", [
    ({"rerun": True}, {}),
    ({}, {"then_task": "publish"}),
    ({"next_tasks": ["review"]}, {"next_tasks": ["publish", "reject"]}),
])
def test_a_decision_that_fails_goes_on_with_the_next_plain_task(run, draft, options):
    result, ran, _ = run(
        {"review": BOOM}, draft=draft, review={**REVIEW, **GO_ON, **options}, publish={}, reject={}, archive={})
    assert ran == ["draft", "review", "archive"]
    assert result == "<archive result>"


@pytest.mark.parametrize("gate, answer, end", [
    ({**GATE, "then_task": "retry", "else_task": "stop"}, "high", ["stop"]),
    (decide(yes=["stop"], no=["retry"]), decision("no"), []),
])
def test_a_choice_that_fails_does_not_use_its_last_answer(run, gate, answer, end):
    _, ran, _ = run({"gate": [answer, BOOM]}, gate={**gate, **GO_ON}, retry={"then_task": "gate"}, stop={})
    assert ran == ["gate", "retry", "gate"] + end


def test_a_restored_run_goes_on_after_the_branch(run):
    specs = {"draft": {}, "review": {**REVIEW, "max_retries": 1}, "publish": {}, "reject": {}, "archive": {}}
    assert run({"review": BOOM}, session="s", **specs)[1] == ["draft", "review"]
    result, ran, prompts = run({"review": decision("no")}, session="s", **specs)
    assert ran == ["review", "reject", "archive"]
    assert "<draft result>" in prompts["review"]
    assert result == "<archive result>"


def test_a_second_team_with_the_same_tasks_does_not_use_old_results(run):
    tasks, specs = [], {"review": REVIEW, "publish": {}, "reject": {}, "archive": {"retain_full_context": True}}
    run({"review": decision("no")}, tasks=tasks, **specs)
    _, ran, prompts = run({"review": decision("yes")}, tasks=tasks, **specs)
    assert ran == ["review", "publish", "archive"]
    assert "<reject result>" not in prompts["archive"]


@pytest.mark.parametrize("options, last", [({}, "check"), ({"then_task": "report"}, "report")])
def test_then_task_goes_on_with_a_branch(run, options, last):
    result, ran, prompts = run(
        {"gate": decision("bad")}, gate=decide(good=["report"], bad=["fix"]), fix={}, check=options, report={})
    assert ran == ["gate", "fix", "check", "report"][:4 if options else 3]
    assert result == f"<{last} result>"
    assert not options or "<check result>" in prompts["report"]


def test_a_branch_can_be_a_decision_when_start_gets_a_text(run):
    result, ran, _ = run(
        {"kind": decision("text"), "review": decision("no")}, content="hello",
        kind=decide(text=["review"], image=["scan"]), review=REVIEW, publish={}, reject={}, scan={}, archive={})
    assert ran == ["kind", "review", "reject", "archive"]
    assert result == "<archive result>"


def test_only_the_first_name_of_a_condition_list_is_a_branch(run):
    review = decide(yes=["publish", "notify"], no=["reject"])
    assert run({"review": decision("yes")}, review=review, publish={}, notify={}, reject={})[1] == [
        "review", "publish", "notify"]


@pytest.mark.parametrize("first", [
    {"condition": {"yes": ["two"], "no": ["three"]}},  # only a decision task chooses by condition
    {"task_type": "loop", "input_file": "rows.csv", "condition": {"done": ["two"]}},
])
def test_other_tasks_with_a_condition_run_in_list_order(run, first):
    _, ran, _ = run({"one": decision("done")}, one=first, two={}, three={})
    assert list(dict.fromkeys(ran)) == ["one", "two", "three"]


def test_async_decisions_without_a_condition_still_overlap():
    running, most = [], []

    async def achat(prompt, *args, **kwargs):
        running.append(prompt)
        await asyncio.sleep(0.05)
        most.append(len(running))
        running.pop()
        return decision("yes")

    agent = Agent(name="A", instructions="x", model="gpt-4o-mini", output="silent", rules=False)
    agent.achat = achat
    tasks = [Task(name=n, description=n, agent=agent, task_type="decision", **ASYNC) for n in "ab"]
    asyncio.run(AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent").astart())
    assert max(most) == 2
