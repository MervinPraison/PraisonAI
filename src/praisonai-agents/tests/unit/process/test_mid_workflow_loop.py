"""A loop task runs each row once, wherever it stands, in start() and in astart()."""

import asyncio

import pytest

from praisonaiagents import Agent, AgentTeam, Task


class Fake(Agent):
    """Notes which task it was asked for and answers "done"."""

    def chat(self, prompt, *args, **kwargs):
        text = str(prompt)
        self.asked.append(next((t for t in self.known if t in text), "?"))
        self.prompts.append(text)
        if self.fail_on and self.fail_on in text:
            raise ValueError("kaboom")
        return self.answers.get(self.asked[-1], "done")

    async def achat(self, prompt, *args, **kwargs):
        return self.chat(prompt)


ROWS = ["one", "two"]


@pytest.fixture(autouse=True)
def rows_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "rows.txt").write_text("ROW one\nROW two\n")
    (tmp_path / "empty.txt").write_text("\n")


@pytest.fixture
def agent():
    made = Fake(name="w", instructions="x", output="silent")
    made.asked, made.prompts, made.answers, made.fail_on = [], [], {}, None
    made.known = ["ROW one", "ROW two", "STEP a", "STEP b", "STEP z"]
    return made


def make_team(agent, names, **loop_options):
    options = {"input_file": "rows.txt", **loop_options}
    tasks = [
        Task(name=name, description="each row" if name.startswith("loop") else f"STEP {name}",
             expected_output="x", agent=agent, is_start=i == 0,
             **({"next_tasks": names[i + 1:i + 2]}),
             **({"task_type": "loop", **options} if name.startswith("loop") else {}))
        for i, name in enumerate(names)
    ]
    return AgentTeam(agents=[agent], tasks=tasks, process="workflow", output="silent")


def start(team, **kwargs):
    return team.start(**kwargs)


def astart(team, **kwargs):
    return asyncio.run(team.astart(**kwargs))


both = pytest.mark.parametrize("run", [start, astart])


def expected(names):
    calls = []
    for name in names:
        calls += ["ROW one", "ROW two"] if name.startswith("loop") else [f"STEP {name}"]
    return calls


@both
@pytest.mark.parametrize("names", [
    ["loop"], ["loop", "z"], ["a", "loop"], ["a", "loop", "z"], ["a", "loop", "loop2", "z"], ["loop", "b", "loop2"],
], ids="-".join)
def test_each_row_runs_once_and_in_order(names, run, agent):
    agent.answers = {"STEP z": "the last answer"}
    team = make_team(agent, names)

    answer = run(team)

    assert agent.asked == expected(names)
    assert answer == ("the last answer" if names[-1] == "z" else "done")
    loops = [task for task in team.tasks.values() if task.task_type == "loop"]
    assert [task.status for task in loops] == ["completed"] * len(loops)


@both
def test_next_task_gets_the_result_of_the_loop(run, agent):
    agent.answers = {"ROW two": "answer of the second row"}
    team = make_team(agent, ["a", "loop", "z"])

    run(team)

    assert "answer of the second row" in agent.prompts[-1]


@both
def test_second_run_of_a_team_runs_the_same_rows_again(run, agent):
    team = make_team(agent, ["a", "loop", "z"])
    run(team)
    count = len(team.tasks)
    agent.asked.clear()

    run(team)

    assert agent.asked == expected(["a", "loop", "z"])
    assert len(team.tasks) == count


@both
def test_loop_reached_and_left_through_conditions(run, agent):
    decide = Task(name="a", description="STEP a", expected_output="x", agent=agent, is_start=True,
                  task_type="decision", condition={"done": ["loop"], "no": "exit"})
    loop = Task(name="loop", description="each row", expected_output="x", agent=agent,
                task_type="loop", input_file="rows.txt", condition={"done": ["z"]})
    skipped = Task(name="b", description="STEP b", expected_output="x", agent=agent)
    last = Task(name="z", description="STEP z", expected_output="x", agent=agent)
    for task in (decide, loop):
        task.output_pydantic = None  # the stand-in agent answers in plain text
    team = AgentTeam(agents=[agent], tasks=[decide, loop, skipped, last], process="workflow", output="silent")
    loop.next_tasks, decide.next_tasks = [], []

    run(team)

    assert agent.asked == ["STEP a", "ROW one", "ROW two", "STEP z"]


@both
def test_loop_over_an_empty_file_goes_on_with_the_next_task(run, agent):
    team = make_team(agent, ["a", "loop", "z"], input_file="empty.txt")

    run(team)

    assert agent.asked == ["STEP a", "STEP z"]
    assert {task.status for task in team.tasks.values()} == {"completed"}


@both
@pytest.mark.parametrize("names", [["a", "loop", "z"], ["loop", "z"]], ids="-".join)
def test_loop_over_a_missing_file_fails_with_its_reason(names, run, agent):
    team = make_team(agent, names, input_file="missing.txt")

    result = run(team, return_dict=True)

    assert agent.asked == [f"STEP {name}" for name in names if name == "a"]
    # "z" depends on the loop, so it is not run on missing data.
    assert [task.status for task in team.tasks.values()][-2:] == ["failed", "failed"]
    assert "missing.txt" in " ".join(result["task_errors"].values())


@both
def test_a_missing_file_at_the_end_does_not_look_like_an_answer(run, agent):
    team = make_team(agent, ["a", "loop"], input_file="missing.txt")

    result = run(team)

    assert isinstance(result, dict)
    assert "missing.txt" in " ".join(result["task_errors"].values())
    assert team._team_stopped


@both
def test_on_error_continue_goes_on_after_a_missing_file(run, agent):
    team = make_team(agent, ["a", "loop", "z"], input_file="missing.txt", on_error="continue")

    assert run(team) == "done"
    assert agent.asked == ["STEP a", "STEP z"]


@both
@pytest.mark.parametrize("route", [{"condition": {"done": ["z"]}}, {"when": "1 == 1", "then_task": "z"}], ids=["done", "when"])
def test_a_task_reached_only_by_a_condition_gets_the_result_of_the_loop(run, agent, route):
    agent.answers = {"ROW two": "answer of the second row"}
    team = make_team(agent, ["a", "loop", "z"])
    tasks = list(team.tasks.values())
    loop = Task(name="loop", description="each row", expected_output="x", agent=agent,
                task_type="loop", input_file="rows.txt", **route)
    team = AgentTeam(agents=[agent], tasks=[tasks[0], loop, tasks[2]], process="workflow", output="silent")
    loop.next_tasks = []

    for _ in range(2):  # a second run too
        agent.prompts.clear()
        run(team)
        assert len(agent.prompts) == 4
        assert agent.prompts[-1].count("answer of the second row") == 1


@both
def test_loop_without_a_file_reads_tasks_csv(run, agent, tmp_path):
    (tmp_path / "tasks.csv").write_text("ROW one\nROW two\n")
    team = make_team(agent, ["a", "loop", "z"], input_file=None)

    run(team)

    assert agent.asked == expected(["a", "loop", "z"])


@both
@pytest.mark.parametrize("b_next, order", [
    ([], ["STEP a", "ROW one", "ROW two", "STEP z", "STEP b"]),
    (["z"], ["STEP a", "ROW one", "ROW two", "STEP b", "STEP z"]),
    (["loop"], ["STEP a", "STEP b", "ROW one", "ROW two", "STEP z"]),
], ids=["apart", "joins after the loop", "joins at the loop"])
def test_a_branch_beside_the_loop_runs_too(run, agent, b_next, order):
    team = make_team(agent, ["a", "loop", "z"])
    tasks = list(team.tasks.values())
    beside = Task(name="b", description="STEP b", expected_output="x", agent=agent, next_tasks=b_next)
    tasks[0].next_tasks = ["loop", "b"]
    team = AgentTeam(agents=[agent], tasks=[*tasks, beside], process="workflow", output="silent")

    run(team)

    assert agent.asked == order


@both
def test_a_failed_row_ends_the_workflow_as_any_failed_task_does(run, agent):
    agent.fail_on = "ROW one"
    team = make_team(agent, ["a", "loop", "z"])

    result = run(team, return_dict=True)

    assert list(dict.fromkeys(agent.asked)) == ["STEP a", "ROW one"]
    assert "kaboom" in " ".join(result["task_errors"].values())
