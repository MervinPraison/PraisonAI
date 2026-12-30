"""The structure check of recipes and the recipe that is written when no model answers."""

import pytest
import yaml

from praisonai_code.cli.features.recipe_creator import RecipeCreator
from praisonai_code.cli.features.yaml_utils import validate_yaml_structure

AGENTS = {"a": {"role": "r", "goal": "g"}, "b": {"role": "r", "goal": "g"}}
STEP = {"agent": "a", "action": "x"}


def _check(*steps):
    return validate_yaml_structure(yaml.dump({"agents": AGENTS, "steps": list(steps)}))


@pytest.mark.parametrize("step", [
    STEP,
    {"parallel": [STEP, {"agent": "b"}]},
    {"route": {"yes": ["a"], "default": "b"}},
    {"loop": {"over": "items"}, "steps": [STEP]},
    {"if": {"condition": "1", "then": [STEP], "else": [{"parallel": [STEP]}]}},
    {"include": "other"},
], ids=["plain", "parallel", "route", "loop", "if", "include"])
def test_steps_that_the_workflow_parser_runs_are_accepted(step):
    assert _check(step) == (True, [])


@pytest.mark.parametrize("step, fault", [
    ({"agent": "a"}, "missing 'action'"),
    ({"parallel": []}, "nonempty list"),
    ({"parallel": [{"agent": "ghost"}]}, "branch 1 must name a defined agent"),
    ({"if": {"condition": "1", "then": [{"parallel": ["a"]}]}}, "step 1 parallel branch 1"),
    ({"route": {"default": [{"agent": "a"}]}}, "must lead to agent names"),
], ids=["no-action", "empty-group", "undefined-branch", "nested", "route-to-a-mapping"])
def test_a_step_that_cannot_run_is_reported(step, fault):
    valid, errors = _check(step)
    assert valid is False
    assert any(fault in error for error in errors), errors


@pytest.mark.parametrize("text", ["I cannot help with that.", "- a\n- b", ""])
def test_text_that_is_not_a_recipe_is_reported(text):
    valid, errors = validate_yaml_structure(text)
    assert valid is False and errors


@pytest.mark.parametrize("goal", ['say "hi": now', "a\nb: c", "x\x85y\uffff", "\u0bb5 \U0001f600", "# no"])
def test_the_fallback_recipe_holds_any_goal(goal):
    text = RecipeCreator()._get_fallback_yaml(goal, [])
    assert yaml.safe_load(text)["topic"] == goal
