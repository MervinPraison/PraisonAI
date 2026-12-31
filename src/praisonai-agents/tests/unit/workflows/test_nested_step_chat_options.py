"""An agent step asks the same of its agent inside a pattern as at the top level."""

import pytest

from praisonaiagents import Agent, Task
from praisonaiagents.workflows import If, Workflow, WorkflowPlanningConfig, loop, parallel, repeat, route

PLACES = {
    "top": lambda step: step,
    "route": lambda step: route({"default": [step]}),
    "if": lambda step: If(condition="1 == 1", then_steps=[step]),
    "repeat": lambda step: repeat(step, max_iterations=1),
    "loop": lambda step: loop(step, over="xs"),
    "parallel": lambda step: parallel([step]),
}


@pytest.fixture
def chats(monkeypatch):
    seen = []

    def chat(self, prompt, **kwargs):
        seen.append((self, prompt, kwargs))
        return "ok"

    monkeypatch.setattr(Agent, "chat", chat)
    return seen


def _run(place, step, variables=None, **options):
    result = Workflow(steps=[PLACES[place](step)], variables={"xs": ["x"], **(variables or {})}, **options).start("go")
    assert result["status"] == "completed"


@pytest.mark.parametrize("place", PLACES)
def test_images_and_tool_choice_reach_the_agent(chats, place):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    agent._yaml_tool_choice = "required"
    _run(place, Task(name="t", agent=agent, action="describe", images=["a.png"]))
    [(_, _, kwargs)] = chats
    assert kwargs["attachments"] == ["a.png"]
    assert kwargs["tool_choice"] == "required"


@pytest.mark.parametrize("place", PLACES)
def test_an_image_variable_reaches_the_agent(chats, place):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    _run(place, Task(name="t", agent=agent, action="describe"), {"image_url": "https://example.com/a.png"})
    assert chats[0][2]["attachments"] == ["https://example.com/a.png"]


def test_a_loop_over_images_attaches_each_one(chats, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("a.png", "b.png"):
        (tmp_path / name).write_bytes(b"x")
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    Workflow(steps=[loop(Task(name="t", agent=agent, action="describe"), over="files", var_name="image")],
             variables={"files": ["a.png", "b.png"]}).start("go")
    assert [kwargs["attachments"] for _, _, kwargs in chats] == [["a.png"], ["b.png"]]


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("value", ["nginx:latest", "output.png", {"id": 7}])
def test_an_image_variable_that_names_no_file_stays_text(chats, place, value):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    _run(place, Task(name="t", agent=agent, action="scan {{image}}"), {"image": value})
    [(_, prompt, kwargs)] = chats
    assert "attachments" not in kwargs
    assert prompt.startswith(f"scan {value}")


def test_a_missing_image_file_is_named_in_the_log(chats, caplog):
    agent = Agent(name="a", instructions="x", model="gpt-4o-mini")
    _run("top", Task(name="t", agent=agent, action="describe"), {"image_path": "missing.png"})
    assert "attachments" not in chats[0][2]
    assert "'image_path' names no existing file" in caplog.text


@pytest.mark.parametrize("place", PLACES)
def test_reasoning_reaches_the_prompt(chats, place):
    _run(place, Task(name="t", action="write"), planning=WorkflowPlanningConfig(reasoning=True))
    assert chats[-1][1].startswith("Think step by step")  # the first call makes the plan


@pytest.mark.parametrize("place", PLACES)
def test_a_step_without_an_agent_keeps_its_tools(chats, place):
    def lookup(q: str) -> str:
        """Look something up."""
        return q

    _run(place, Task(name="t", action="write", tools=[lookup]))
    assert chats[0][0].tools == [lookup]
