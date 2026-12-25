"""How the recipe optimizer checks and repairs the YAML it writes back."""

import yaml

from praisonai.cli.features.recipe_optimizer import RecipeOptimizer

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
