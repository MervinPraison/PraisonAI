"""A recipe that does not succeed is a failure for those who run it."""

import pytest

from praisonai.recipe.bridge import execute_resolved_recipe, resolve
from praisonai.recipe.exceptions import RecipeExecutionError
from praisonai.scheduler import AgentScheduler

AGENTS = ("agents: [{name: a, role: r, goal: g, backstory: b}]\n"
          "tasks: [{name: t, agent: a, description: d}]\n")


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.chdir(tmp_path)

    def make(extra=""):
        folder = tmp_path / "r"
        folder.mkdir()
        (folder / "TEMPLATE.yaml").write_text(f'name: r\nversion: "1.0.0"\n{extra}')
        (folder / "agents.yaml").write_text(AGENTS)
        return str(folder)

    return make


def test_the_scheduler_counts_a_missing_variable_as_a_failure(recipe):
    successes, failures = [], []
    scheduler = AgentScheduler.from_recipe(
        recipe("requires: {env: [NOT_SET_ANYWHERE]}\n"),
        on_success=successes.append, on_failure=failures.append)
    scheduler._execute_with_retry(1)
    assert successes == [] and "NOT_SET_ANYWHERE" in failures[0]
    assert scheduler.get_stats()["failed_executions"] == 1


def test_a_recipe_given_by_its_folder_runs_from_anywhere(recipe, tmp_path, monkeypatch):
    from praisonaiagents import Agent

    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: "done")
    folder = recipe()
    resolved = resolve(folder)
    monkeypatch.chdir("/")
    assert execute_resolved_recipe(resolved).ok


def test_a_missing_variable_raises_with_its_status(recipe):
    with pytest.raises(RecipeExecutionError) as error:
        execute_resolved_recipe(resolve(recipe("requires: {env: [NOT_SET_ANYWHERE]}\n")))
    assert error.value.details["status"] == "missing_deps"
