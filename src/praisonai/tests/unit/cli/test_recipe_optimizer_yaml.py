"""How the recipe optimizer checks and repairs the YAML it writes back."""

from types import SimpleNamespace

import pytest
import yaml

from praisonai.cli.features import recipe_optimizer
from praisonai.cli.features.recipe_optimizer import RecipeOptimizer
from praisonai.code.utils.file_utils import atomic_write

AGENTS = {"agents": {"a": {"role": "r", "goal": "g"}}, "steps": [{"agent": "a", "action": "x"}]}


def _apply(tmp_path, monkeypatch, original, answer):
    (tmp_path / "agents.yaml").write_text(original)
    optimizer = RecipeOptimizer()
    monkeypatch.setattr(optimizer, "_complete", lambda *a, **k: answer)
    applied = optimizer.apply_improvements(tmp_path, ["be better"])
    return applied, (tmp_path / "agents.yaml").read_text()


def test_missing_hierarchical_fields_are_added(tmp_path, monkeypatch):
    applied, written = _apply(tmp_path, monkeypatch, yaml.dump(AGENTS), yaml.dump(AGENTS))
    data = yaml.safe_load(written)
    assert applied
    assert list(data)[:2] == ["process", "manager_llm"]
    assert (data["process"], data["manager_llm"]) == ("hierarchical", "gpt-6-luna")


def test_hierarchical_fields_of_the_original_are_restored(tmp_path, monkeypatch):
    original = {"process": "hierarchical", "manager_llm": "gpt-4o", **AGENTS}
    changed = {"process": "sequential", "manager_llm": "other", "metadata": {"name": "n"}, **AGENTS}
    _, written = _apply(tmp_path, monkeypatch, yaml.dump(original), yaml.dump(changed))
    data = yaml.safe_load(written)
    assert list(data)[:3] == ["metadata", "process", "manager_llm"]
    assert (data["process"], data["manager_llm"]) == ("hierarchical", "gpt-4o")


def test_broken_yaml_keeps_the_original_file(tmp_path, monkeypatch):
    applied, written = _apply(tmp_path, monkeypatch, "agents: {}\n", "agents: [unclosed")
    assert not applied
    assert written == "agents: {}\n"


def test_structure_errors():
    check = RecipeOptimizer()._validate_yaml_structure
    assert check(yaml.dump(AGENTS)) == (True, [])
    assert check("") == (False, ["YAML is empty"])
    assert check("agents: {a: {role: r, tools: x}}\nsteps: [{agent: a}, 3]") == (False, [
        "Agent 'a' missing 'goal' field",
        "Agent 'a' tools must be a list",
        "Step 1 missing 'action' field",
        "Step 2 must be a dictionary",
    ])


A, B = {"role": "r", "goal": "g"}, {"role": "r2", "goal": "g2"}
STEP_A, STEP_B = {"agent": "a", "action": "x"}, {"agent": "b", "action": "y"}
TWO = {"agents": {"a": A, "b": B}, "steps": [STEP_A, STEP_B]}


@pytest.mark.parametrize("answer", [
    "I am sorry, I cannot help with that request.",
    "I cannot change the agents and steps of this recipe.",
    "",
    "note: no",
    "- a\n- b",
    yaml.dump({"agents": TWO["agents"]}),
    yaml.dump({**TWO, "agents": {"a": A}}),
    yaml.dump({**TWO, "steps": [STEP_A]}),
    yaml.dump({**TWO, "steps": [STEP_A, {"agent": "b"}]}),
], ids=["sentence", "sentence-with-keywords", "empty", "other-mapping", "list",
        "no-steps", "lost-agent", "lost-step", "step-lost-its-action"])
def test_an_incomplete_answer_never_touches_the_recipe(tmp_path, monkeypatch, caplog, answer):
    original = "# mine\n" + yaml.dump(TWO)
    with caplog.at_level("WARNING", logger=recipe_optimizer.__name__):
        applied, written = _apply(tmp_path, monkeypatch, original, answer)
    assert applied is False
    assert written == original
    assert not (tmp_path / "agents.yaml.bak").exists()
    assert "was not changed" in caplog.text


def test_a_fault_the_recipe_already_had_does_not_block(tmp_path, monkeypatch):
    steps = [STEP_A, {"parallel": [STEP_A, STEP_B]}]
    better = {"agents": {"a": {**A, "goal": "better"}, "b": B}, "steps": steps}
    applied, written = _apply(
        tmp_path, monkeypatch, yaml.dump({**TWO, "steps": steps}), yaml.dump(better))
    data = yaml.safe_load(written)
    assert applied is True
    assert data["agents"]["a"]["goal"] == "better"
    assert data["steps"] == steps


def test_a_valid_new_parallel_group_can_be_added(tmp_path, monkeypatch):
    parallel = {"parallel": [STEP_A, {"agent": "b"}], "on_failure": "fail_fast"}
    answer = {**TWO, "steps": [*TWO["steps"], parallel]}

    applied, written = _apply(tmp_path, monkeypatch, yaml.dump(TWO), yaml.dump(answer))

    assert applied
    assert yaml.safe_load(written)["steps"][-1] == parallel


@pytest.mark.parametrize("parallel", [
    {"parallel": []},
    {"parallel": [STEP_A, {"agent": "unknown"}]},
    {"parallel": [STEP_A, "b"]},
    {"parallel": [STEP_A, STEP_B], "context": "unknown"},
    {"parallel": [STEP_A, STEP_B], "on_failure": "unknown"},
])
def test_an_invalid_new_parallel_group_keeps_the_recipe(tmp_path, monkeypatch, parallel):
    original = yaml.dump(TWO)
    answer = yaml.dump({**TWO, "steps": [*TWO["steps"], parallel]})

    applied, written = _apply(tmp_path, monkeypatch, original, answer)

    assert applied is False
    assert written == original
    assert not (tmp_path / "agents.yaml.bak").exists()


def test_the_backup_is_the_recipe_from_before_the_run(tmp_path, monkeypatch):
    original = yaml.dump(TWO)
    recipe = tmp_path / "agents.yaml"
    recipe.write_text(original)
    optimizer = RecipeOptimizer(max_iterations=4)
    report = SimpleNamespace(overall_score=3.0, agent_scores=[], recommendations=["x"])
    monkeypatch.setattr(optimizer, "run_iteration", lambda *a, **k: (report, "t"))
    goals = []

    def complete(*args, **kwargs):
        goals.append(f"goal {len(goals)}")
        return yaml.dump({**TWO, "agents": {"a": {**A, "goal": goals[-1]}, "b": B}})

    monkeypatch.setattr(optimizer, "_complete", complete)
    optimizer.optimize(tmp_path)
    assert len(goals) == 6  # three rounds, each proposes and applies
    assert yaml.safe_load(recipe.read_text())["agents"]["a"]["goal"] == goals[-1]
    assert (tmp_path / "agents.yaml.bak").read_text() == original

    # A new run backs up the file as that run found it.
    before_second_run = recipe.read_text()
    optimizer.optimize(tmp_path)
    assert (tmp_path / "agents.yaml.bak").read_text() == before_second_run


def test_a_failed_write_keeps_the_recipe(tmp_path, monkeypatch):
    calls = []

    def fail_on_second_call(path, content):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        atomic_write(path, content)

    monkeypatch.setattr(recipe_optimizer, "atomic_write", fail_on_second_call)
    original = yaml.dump(TWO)
    applied, written = _apply(tmp_path, monkeypatch, original, original)
    assert applied is False
    assert written == original
    assert calls == [str(tmp_path / "agents.yaml.bak"), str(tmp_path / "agents.yaml")]


def test_the_recipe_is_written_as_utf8(tmp_path, monkeypatch):
    goal = "Un café à 日本"
    answer = yaml.dump({**TWO, "agents": {"a": {**A, "goal": goal}, "b": B}}, allow_unicode=True)
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump(TWO), answer)
    written = (tmp_path / "agents.yaml").read_bytes().decode("utf-8")
    assert applied is True
    assert goal in written
    assert yaml.safe_load(written)["agents"]["a"]["goal"] == goal
