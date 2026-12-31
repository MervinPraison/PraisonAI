"""How the recipe optimizer checks and repairs the YAML it writes back."""

from types import SimpleNamespace

import pytest
import yaml

from praisonai.cli.features import recipe_optimizer
from praisonai.cli.features.recipe_optimizer import RecipeOptimizer

AGENTS = {"agents": {"a": {"role": "r", "goal": "g"}}, "steps": [{"agent": "a", "action": "x"}]}


def _apply(tmp_path, monkeypatch, original, answer):
    (tmp_path / "agents.yaml").write_text(original)
    optimizer = RecipeOptimizer()
    monkeypatch.setattr(optimizer, "_complete", lambda *a, **k: answer)
    applied = optimizer.apply_improvements(tmp_path, ["be better"])
    return applied, (tmp_path / "agents.yaml").read_text(encoding="utf-8")


def test_missing_hierarchical_fields_are_not_added(tmp_path, monkeypatch):
    applied, written = _apply(tmp_path, monkeypatch, yaml.dump(AGENTS), yaml.dump(AGENTS))
    data = yaml.safe_load(written)
    assert applied
    assert "process" not in data and "manager_llm" not in data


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
    yaml.dump({**TWO, "steps": [*TWO["steps"], {"loop": {"over": "items"}}]}),
    yaml.dump({**TWO, "steps": [*TWO["steps"], {"steps": [STEP_A]}]}),
], ids=["sentence", "sentence-with-keywords", "empty", "other-mapping", "list",
        "no-steps", "lost-agent", "lost-step", "step-lost-its-action", "loop-without-steps", "steps-without-loop"])
def test_an_incomplete_answer_never_touches_the_recipe(tmp_path, monkeypatch, caplog, answer):
    original = "# mine\n" + yaml.dump(TWO)
    with caplog.at_level("WARNING", logger=recipe_optimizer.__name__):
        applied, written = _apply(tmp_path, monkeypatch, original, answer)
    assert applied is False
    assert written == original
    assert not (tmp_path / "agents.yaml.bak").exists()
    assert "was not changed" in caplog.text


def test_a_fault_the_recipe_already_had_does_not_block(tmp_path, monkeypatch):
    steps = [STEP_A, {"agent": "b"}]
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

    def fail(path, content):
        calls.append(path)
        raise OSError("disk full")

    monkeypatch.setattr(recipe_optimizer, "atomic_write", fail)
    original = yaml.dump(TWO)
    applied, written = _apply(tmp_path, monkeypatch, original, original)
    assert applied is False
    assert written == original
    assert calls == [str(tmp_path / "agents.yaml")]
    assert (tmp_path / "agents.yaml.bak").read_text() == original


def test_the_recipe_is_written_as_utf8(tmp_path, monkeypatch):
    goal = "Un café à 日本"
    answer = yaml.dump({**TWO, "agents": {"a": {**A, "goal": goal}, "b": B}}, allow_unicode=True)
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump(TWO), answer)
    written = (tmp_path / "agents.yaml").read_bytes().decode("utf-8")
    assert applied is True
    assert goal in written
    assert yaml.safe_load(written)["agents"]["a"]["goal"] == goal


C = {"role": "r3", "goal": "g3"}
STEP_C = {"agent": "c", "action": "z"}
GROUP = {"parallel": [STEP_A, STEP_B, STEP_C]}
ROUTE = {"route": {"technical": ["a", "b"], "default": "c"}}


def _recipe(*steps, key="agents"):
    return {key: {"a": A, "b": B, "c": C}, "steps": list(steps)}


@pytest.mark.parametrize("key", ["agents", "roles"])
@pytest.mark.parametrize("before, after", [
    ([GROUP], [{"parallel": [STEP_A]}]),
    ([GROUP], [{"parallel": [STEP_A]}, STEP_A, STEP_A]),
    ([GROUP], [{"parallel": [STEP_A, STEP_B, {"agent": "c"}]}]),
    ([GROUP], [{"parallel": [STEP_A, STEP_B, {"agent": "unknown", "action": "z"}]}]),
    ([{"loop": {"over": "items"}, "steps": [GROUP]}],
     [{"loop": {"over": "items"}, "steps": [{"parallel": [STEP_A]}]}]),
    ([{"loop": {"over": "items", "steps": [STEP_A, STEP_B]}}],
     [{"loop": {"over": "items", "steps": [STEP_A]}}]),
    ([{"if": {"condition": "1", "then": [STEP_A], "else": [STEP_B]}}],
     [{"if": {"condition": "1", "then": [STEP_A]}}]),
    ([{"if": {"condition": "1", "then": [STEP_A, STEP_B]}}],
     [{"if": {"condition": "1", "then": [STEP_A]}}]),
    ([{"repeat": {"steps": [STEP_A, STEP_B]}}], [{"repeat": {"steps": [STEP_A]}}]),
    ([ROUTE], [{"route": {"technical": ["a", "b"]}}]),
    ([ROUTE], [{"route": {"technical": ["a"], "default": "c"}}]),
], ids=["branches", "branches-hidden-by-new-steps", "branch-action", "branch-agent",
        "branches-in-a-loop", "loop-step", "else", "then", "repeat", "route", "route-agent"])
def test_work_lost_inside_a_step_keeps_the_recipe(tmp_path, monkeypatch, key, before, after):
    original = yaml.dump(_recipe(*before, key=key))
    applied, written = _apply(tmp_path, monkeypatch, original, yaml.dump(_recipe(*after, key=key)))
    assert applied is False
    assert written == original


@pytest.mark.parametrize("tasks", [
    {"t1": {"description": "x"}},
    {"t1": {"description": "x"}, "t2": {"expected_output": "o"}},
    None,
], ids=["one-task", "description", "all-tasks"])
def test_a_role_that_lost_a_task_keeps_the_recipe(tmp_path, monkeypatch, tasks):
    full = {"t1": {"description": "x"}, "t2": {"description": "y", "expected_output": "o"}}
    original = yaml.dump({"roles": {"a": {**A, "tasks": full}, "b": B}})
    answer = yaml.dump({"roles": {"a": {**A, "tasks": tasks}, "b": B}})
    applied, written = _apply(tmp_path, monkeypatch, original, answer)
    assert applied is False
    assert written == original


@pytest.mark.parametrize("key", ["agents", "roles"])
@pytest.mark.parametrize("before, after", [
    ([{"parallel": [STEP_A, STEP_B]}], [GROUP]),
    ([GROUP], [{"parallel": [STEP_C, STEP_A, {**STEP_B, "action": "better"}]}]),
    ([GROUP], [STEP_A, {**GROUP, "context": "truncate"}]),
    ([{"parallel": [STEP_A, {"agent": "b"}]}], [{"parallel": [STEP_A, STEP_B]}]),
    ([{"parallel": [STEP_A, {"agent": "b", "description": "y"}]}], [{"parallel": [STEP_A, STEP_B]}]),
    ([STEP_A], [STEP_A, GROUP]),
    ([{"loop": {"over": "items", "parallel": True}, **STEP_A}],
     [{"loop": {"over": "items", "parallel": True}, **STEP_A, "action": "better"}]),
], ids=["branch-added", "reordered-and-reworded", "step-before", "action-added",
        "description-to-action", "group-added", "loop-flag"])
def test_a_valid_edit_around_a_group_is_applied(tmp_path, monkeypatch, key, before, after):
    answer = _recipe(*after, key=key)
    applied, written = _apply(
        tmp_path, monkeypatch, yaml.dump(_recipe(*before, key=key)), yaml.dump(answer))
    assert applied is True
    assert yaml.safe_load(written)["steps"] == after


@pytest.mark.parametrize("before", [[STEP_A], [{"agent": "a"}], [ROUTE]],
                         ids=["plain", "step-without-action", "route"])
@pytest.mark.parametrize("step", [
    STEP_B, ROUTE, {"include": "other"},
    {"loop": {"over": "items"}, "steps": [STEP_B]},
    {"loop": {"over": "items", "step": "b"}},
    {"if": {"condition": "1", "then": [STEP_B]}},
], ids=["step", "route", "include", "loop-steps", "loop-step", "if"])
def test_a_valid_step_can_be_put_first(tmp_path, monkeypatch, before, step):
    applied, _ = _apply(tmp_path, monkeypatch,
                        yaml.dump(_recipe(*before)), yaml.dump(_recipe(step, *before)))
    assert applied is True


@pytest.mark.parametrize("key", ["agents", "roles"])
@pytest.mark.parametrize("step", [
    {"agent": "ghost", "action": "x"},
    {"route": {"default": ["ghost"]}},
    {"loop": {"over": "items"}, "steps": [{"agent": "ghost", "action": "x"}]},
], ids=["step", "route", "loop"])
def test_a_new_step_for_an_undefined_agent_keeps_the_recipe(tmp_path, monkeypatch, key, step):
    original = yaml.dump(_recipe(STEP_A, key=key))
    applied, written = _apply(tmp_path, monkeypatch, original, yaml.dump(_recipe(STEP_A, step, key=key)))
    assert applied is False
    assert written == original


def test_agents_that_hide_the_roles_keep_the_recipe(tmp_path, monkeypatch):
    recipe = _recipe(STEP_A, STEP_B, key="roles")
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump(recipe), yaml.dump({**recipe, "agents": {"a": A}}))
    assert applied is False


def test_a_step_that_defines_its_agent_inline_can_be_improved(tmp_path, monkeypatch):
    before, after = ({"name": "s", "agent": {"role": "r", "instructions": text}} for text in ("x", "y"))
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump(_recipe(before)), yaml.dump(_recipe(after)))
    assert applied is True


def test_a_loop_may_name_only_the_agent(tmp_path, monkeypatch):
    loop = {"loop": {"over": "items", "step": "a"}}
    original = yaml.dump(_recipe(loop))
    applied, _ = _apply(tmp_path, monkeypatch, original,
                        yaml.dump(_recipe({"loop": {"over": "items"}, "agent": "b", "action": "x"})))
    assert applied is False


def test_a_fault_of_one_agent_does_not_excuse_another(tmp_path, monkeypatch):
    no_goal, full = {"role": "r"}, {"role": "r", "goal": "g"}
    steps = [{"agent": "a1", "action": "x"}, {"agent": "a2", "action": "y"}]
    original = yaml.dump({"agents": {"a1": no_goal, "a2": full}, "steps": steps})
    applied, _ = _apply(tmp_path, monkeypatch, original,
                        yaml.dump({"agents": {"a1": full, "a2": no_goal}, "steps": steps}))
    assert applied is False


TASK = {"tasks": {"t": {"description": "x"}}}
LISTED = {"agents": [{"name": "a", **A}, {"name": "b", **B}], "tasks": [STEP_A, STEP_B]}


@pytest.mark.parametrize("before, after", [
    ({"agents": {"a": A, "b": B}, "steps": [STEP_A]}, {"agents": {"a": A}, "steps": [STEP_A]}),
    ({"roles": {"a": A, "b": B}, "steps": [STEP_A]}, {"roles": {"a": A}, "steps": [STEP_A]}),
    ({"roles": {"a": A}, "steps": [STEP_A]}, {"steps": [STEP_A]}),
    ({"agents": [A, B], "steps": [STEP_A]}, {"agents": [A], "steps": [STEP_A]}),
    (LISTED, {**LISTED, "agents": [{"name": "a", **A}, {"name": "c", **B}]}),
    ({"agents": [{"name": "a", **A, **TASK}]}, {"agents": [{"name": "a", **A}]}),
    ({"agents": {"a": {**A, **TASK}}, "steps": [STEP_A]}, {"agents": {"a": A}, "steps": [STEP_A]}),
    ({"roles": {"a": {**A, **TASK}, "b": B}}, {"roles": {"a": A, "b": {**B, **TASK}}}),
    ({**TWO, "tasks": [STEP_A]}, {**TWO, "tasks": [{"agent": "a"}]}),
    ({**TWO, "tasks": [STEP_A]}, {**TWO, "tasks": {"t": STEP_A}}),
    ({**TWO, "steps": [STEP_A, {"agent": "b"}]}, {**TWO, "steps": [STEP_A, {"agent": "b"}, {"agent": "b"}]}),
    ({**TWO, "variables": {"x": 1}}, TWO),
    ({**TWO, "variables": {"x": 1, "y": 2}}, {**TWO, "variables": {"x": 1}}),
    ({**TWO, "topic": "t"}, TWO),
    ({**TWO, "includes": ["x", "y"]}, {**TWO, "includes": ["x"]}),
    ({**TWO, "steps": [{"include": "x"}, {"include": "y"}]}, {**TWO, "steps": [{"include": "x"}, STEP_A]}),
    ({**TWO, "steps": [{**STEP_A, "expected_output": "x"}]}, {**TWO, "steps": [STEP_A]}),
    ({**TWO, "steps": [{"loop": {"over": "items"}, **STEP_A}]},
     {**TWO, "steps": [{"parallel": [{"loop": {"over": "items"}, **STEP_A}, STEP_B]}]}),
], ids=["unused-agent", "unused-role", "all-roles", "listed-agent", "listed-agent-renamed",
        "listed-agent-task", "agent-task", "moved-task",
        "task-action", "task-shape", "same-fault-twice", "variables", "variable", "topic", "includes",
        "include", "expected-output", "loop-in-a-branch"])
def test_a_loss_that_leaves_the_steps_alone_keeps_the_recipe(tmp_path, monkeypatch, before, after):
    original = yaml.dump(before)
    applied, written = _apply(tmp_path, monkeypatch, original, yaml.dump(after))
    assert (applied, written) == (False, original)


@pytest.mark.parametrize("recipe", [
    {**TWO, "steps": [{"parallel": [STEP_A, "b"]}]},
    {**TWO, "steps": [{"parallel": [{"agent": dict(A)}]}]},
    {**TWO, "steps": [{"parallel": 5}]},
    {**TWO, "steps": [{"loop": "items", **STEP_A}]},
    {**TWO, "steps": [{"agent": "ghost", "action": "x"}]},
    {"agents": [{"name": "a", **A}], "steps": [STEP_A]},
    {"agents": [{"name": "a", **A}], "steps": [{"parallel": [STEP_A]}]},
    LISTED,
    {"agents": [A, B], "tasks": [STEP_A]},
    {"roles": {"a": A, "b": None}, "steps": [STEP_A]},
], ids=["named-branch", "inline-branch", "parallel-number", "loop-text", "undefined-agent",
        "listed-agents", "listed-agents-parallel", "listed-agents-tasks", "unnamed-agents", "empty-role"])
def test_an_odd_recipe_can_still_be_improved(tmp_path, monkeypatch, recipe):
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump(recipe), yaml.dump({**recipe, "topic": "better"}))
    assert applied is True


@pytest.mark.parametrize("original", ["agents: [unclosed", "only text", ""])
def test_a_broken_recipe_takes_only_a_complete_answer(tmp_path, monkeypatch, original):
    assert _apply(tmp_path, monkeypatch, original, yaml.dump({"steps": [STEP_A]})) == (False, original)
    assert _apply(tmp_path, monkeypatch, original, yaml.dump(TWO))[0] is True


def test_a_faulty_group_may_move(tmp_path, monkeypatch):
    before = {**TWO, "steps": [{"parallel": [STEP_A, "b"]}]}
    after = {**TWO, "steps": [STEP_B, {"parallel": [STEP_A, STEP_B, "b"]}]}
    assert _apply(tmp_path, monkeypatch, yaml.dump(before), yaml.dump(after))[0] is True


def test_a_failed_backup_is_tried_again(tmp_path, monkeypatch):
    original, better = yaml.dump(TWO), yaml.dump({**TWO, "topic": "better"})
    optimizer, full = RecipeOptimizer(), [True]
    (tmp_path / "agents.yaml").write_text(original)

    def copy(source, target):
        if full.pop() if full else False:
            raise OSError("disk full")
        target.write_bytes(source.read_bytes())

    monkeypatch.setattr(recipe_optimizer.shutil, "copy2", copy)
    monkeypatch.setattr(optimizer, "_complete", lambda *a, **k: better)
    assert [optimizer.apply_improvements(tmp_path, ["x"]) for _ in range(2)] == [False, True]
    assert (tmp_path / "agents.yaml.bak").read_text() == original


@pytest.mark.parametrize("before, after", [
    ([STEP_A, STEP_B], [{"parallel": [STEP_A, STEP_B]}]),
    ([STEP_A, STEP_B], [{"loop": {"over": "items", "steps": [STEP_A, STEP_B]}}]),
    ([STEP_A, {"agent": "ghost", "action": "x"}], [STEP_A, STEP_B]),
], ids=["parallel", "loop", "undefined-agent"])
def test_steps_may_be_grouped_or_repaired(tmp_path, monkeypatch, before, after):
    applied, _ = _apply(tmp_path, monkeypatch, yaml.dump({**TWO, "steps": before}), yaml.dump({**TWO, "steps": after}))
    assert applied is True


def test_process_and_manager_are_restored(tmp_path, monkeypatch):
    applied, written = _apply(tmp_path, monkeypatch, yaml.dump({**TWO, "process": "hierarchical", "manager_llm": "m"}), yaml.dump(TWO))
    assert applied is True
    assert (yaml.safe_load(written)["process"], yaml.safe_load(written)["manager_llm"]) == ("hierarchical", "m")


LOOP = {"over": "items"}
ROLE_TASKS = {"roles": {"a": {**A, **TASK}, "b": B}}


@pytest.mark.parametrize("before, after", [
    (ROLE_TASKS, {**ROLE_TASKS, "steps": []}),
    (ROLE_TASKS, {**ROLE_TASKS, "steps": [STEP_B]}),
    ({**TWO, "steps": [{"include": "x"}, {"include": "y"}]}, {**TWO, "steps": [{"include": "x"}, {"include": "x"}]}),
    ({**TWO, "includes": ["x", "y"]}, {**TWO, "includes": ["x", {"recipe": "x"}]}),
    (_recipe(ROUTE), _recipe({"route": {"technical": ["a", "b"], "other": "c"}})),
    (_recipe({"if": {"condition": "1", "then": [STEP_A]}}),
     _recipe({"if": {"condition": "1", "then": [{"agent": "a", "description": "x"}]}})),
    (_recipe({"loop": LOOP, "steps": [STEP_A]}), _recipe({"loop": LOOP, "steps": [{"agent": "a", "description": "x"}]})),
    (_recipe({"loop": LOOP, "steps": [STEP_A, STEP_B]}), _recipe(STEP_A, STEP_B)),
    (_recipe({"if": {"condition": "1", "then": [STEP_A], "else": [STEP_B]}}),
     _recipe({"if": {"condition": "1", "then": [STEP_A, STEP_B]}})),
    (_recipe({"repeat": {"until": "ok"}, **STEP_A}), _recipe(STEP_A)),
    (_recipe({"loop": LOOP, "steps": [STEP_A, STEP_B]}), _recipe({"loop": LOOP, **STEP_A, "steps": [STEP_B]})),
    (_recipe(STEP_A, STEP_B), _recipe(STEP_A, {**STEP_A, "steps": [STEP_B]})),
    ({**TWO, "topic": "t"}, {**TWO, "topic": None}),
    ({**TWO, "variables": {"x": 1}}, {**TWO, "variables": {"x": None}}),
    ({**TWO, "process": "workflow"}, TWO),
    ({**TWO, "planning": False}, TWO),
    (_recipe({"if": {"condition": "1", "then": [STEP_A]}}), _recipe({"if": {"then": [STEP_A]}})),
    (_recipe({"loop": LOOP, "steps": [STEP_A]}), _recipe({"loop": {"parallel": True}, "steps": [STEP_A]})),
    (_recipe({"loop": {"from_csv": "x.csv"}, **STEP_A}), _recipe({"loop": {"var_name": "row"}, **STEP_A})),
    (_recipe({"repeat": {"until": "ok"}, **STEP_A}), _recipe({"repeat": {"max_iterations": 3}, **STEP_A})),
    ({"roles": {"a": {**A, "tasks": {"t": STEP_B}}, "b": B, "c": A}},
     {"roles": {"a": A, "b": B, "c": {**A, "tasks": {"t": STEP_B}}}}),
    (_recipe({"loop": {**LOOP, "step": "ghost"}, **STEP_A}), _recipe({"loop": {**LOOP, "step": "ghost"}, "agent": "b", "action": "x"})),
    (_recipe({"loop": {**LOOP, "step": "ghost"}, **STEP_A}), _recipe({"loop": {**LOOP, "step": "ghost"}, "agent": "a"})),
    (_recipe({"loop": LOOP, **STEP_A}), _recipe({"loop": LOOP, **STEP_A, "step": "b"})),
    (_recipe({"loop": LOOP, "step": STEP_A}), _recipe({"loop": LOOP, "step": {**STEP_B, "parallel": [STEP_A]}})),
    (_recipe({"route": {"default": ["a"]}}), _recipe({"route": {"default": [{"agent": "a"}]}})),
], ids=["role-tasks-hidden-by-empty-steps", "role-tasks-hidden-by-steps", "include-duplicated", "includes-duplicated",
        "route-renamed", "description-in-then", "description-in-a-loop", "loop-removed", "else-merged",
        "repeat-removed", "agent-beside-loop-steps", "steps-beside-an-agent", "emptied-text", "emptied-variable", "process",
        "false-setting", "condition", "loop-list", "loop-file", "until", "role-task-moved", "agent-beside-an-undefined-step",
        "action-beside-an-undefined-step", "step-put-before-the-agent",
        "group-beside-an-agent", "route-to-a-mapping"])
def test_work_that_would_no_longer_run_keeps_the_recipe(tmp_path, monkeypatch, before, after):
    original = yaml.dump(before)
    applied, written = _apply(tmp_path, monkeypatch, original, yaml.dump(after))
    assert (applied, written) == (False, original)


@pytest.mark.parametrize("before, after", [
    ([GROUP], [STEP_A, STEP_B, STEP_C]),
    ([{"loop": {**LOOP, "step": "a"}}], [{"loop": LOOP, "agent": "a"}]),
    ([{"loop": {**LOOP, "step": "a"}}], [{"loop": LOOP, "step": {"agent": "a"}}]),
    ([{"loop": LOOP, **STEP_B, "steps": [STEP_A]}], [{"loop": LOOP, "steps": [STEP_A]}]),
    ([STEP_A], [STEP_A, {"if": {"condition": "1", "then": [{"agent": "b"}]}}]),
    ([STEP_A], [STEP_A, {"loop": LOOP, "include": "other"}]),
    ([STEP_A], [STEP_A, {"repeat": {"until": "ok"}, "agent": "b"}]),
    ([{"repeat": {"until": "ok"}, **STEP_A}], [{"repeat": {"until": "approved"}, **STEP_A}]),
    ([{"loop": LOOP, **STEP_A}], [{"loop": {"from_csv": "items.csv"}, **STEP_A}]),
], ids=["ungrouped", "loop-agent", "loop-step", "ignored-agent-removed", "then-without-action",
        "loop-include", "repeat", "other-until", "other-loop-source"])
def test_the_same_work_in_another_form_is_applied(tmp_path, monkeypatch, before, after):
    applied, written = _apply(tmp_path, monkeypatch, yaml.dump(_recipe(*before)), yaml.dump(_recipe(*after)))
    assert applied is True
    assert yaml.safe_load(written)["steps"] == after


@pytest.mark.parametrize("step", [
    {"route": None}, {"include": None}, {"include": {"input": "x"}}, {"if": None}, {"loop": None, **STEP_A},
    {"if": {"condition": "1", "then": [STEP_A], "else": None}},
    {"if": {"condition": "1", "then": []}},
    {"repeat": {"steps": [STEP_A]}},
    {"loop": LOOP, "steps": [{**GROUP, "context": "unknown"}]},
    {"if": {"condition": "1", "then": [{"loop": LOOP}]}},
    {"if": {"condition": "1", "then": ["a"]}},
    {"loop": {**LOOP, "context": "summarize"}, **STEP_A}, {"loop": {**LOOP, "context": "summarize"}, "steps": [STEP_A]},
], ids=["route", "include", "include-without-name", "if", "loop", "else", "then", "repeat",
        "group-in-a-loop", "loop-in-then", "name-in-then", "loop-context", "loop-context-steps"])
def test_a_new_step_that_cannot_run_keeps_the_recipe(tmp_path, monkeypatch, caplog, step):
    original = yaml.dump(_recipe(STEP_A))
    applied, written = _apply(tmp_path, monkeypatch, original, yaml.dump(_recipe(STEP_A, step)))
    assert (applied, written) == (False, original)
    assert "Step 2" in caplog.text


@pytest.mark.parametrize("step", [
    STEP_A, GROUP, ROUTE, {"include": "x"}, {"include": {"recipe": "x"}},
    {"if": {"condition": "1", "then": [STEP_A], "else": [{"agent": "b"}]}},
    {"loop": LOOP, **STEP_A}, {"loop": LOOP, "steps": [STEP_A, GROUP]}, {"loop": {**LOOP, "steps": [STEP_A]}},
    {"loop": {**LOOP, "step": "a"}}, {"loop": LOOP, "step": {"agent": "a"}}, {"loop": LOOP, "include": "x"},
    {"repeat": {"until": "ok"}, **STEP_A},
], ids=lambda step: "-".join(step))
def test_the_workflow_parser_builds_every_accepted_step(step):
    """The rules are written twice: here a form that the parser gives up shows."""
    from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

    recipe = yaml.dump(_recipe(step))
    assert RecipeOptimizer()._validate_yaml_structure(recipe) == (True, [])
    assert len(YAMLWorkflowParser().parse_string(recipe).steps) == 1


@pytest.mark.parametrize("step", [
    {"repeat": {"steps": [STEP_A]}}, {"loop": LOOP}, {"route": None}, {"if": None},
    {"route": {"default": [{"agent": "a"}]}}, {"loop": {**LOOP, "context": "summarize"}, **STEP_A},
], ids=["repeat", "loop", "route", "if", "route-to-a-mapping", "loop-context"])
def test_the_workflow_parser_refuses_what_the_check_refuses(step):
    from praisonaiagents.workflows.yaml_parser import YAMLWorkflowParser

    recipe = yaml.dump(_recipe(step))
    assert not RecipeOptimizer()._validate_yaml_structure(recipe)[0]
    with pytest.raises((ValueError, AttributeError, TypeError)):
        YAMLWorkflowParser().parse_string(recipe)


def test_the_agent_named_in_a_role_task_can_be_removed(tmp_path, monkeypatch):
    """The parser gives the task to its role and ignores that name."""
    before = {"roles": {"a": {**A, "tasks": {"t": STEP_B}}, "b": B}}
    after = {"roles": {"a": {**A, "tasks": {"t": {"action": "y"}}}, "b": B}}
    assert _apply(tmp_path, monkeypatch, yaml.dump(before), yaml.dump(after))[0] is True


def test_groups_nested_with_anchors_are_checked_quickly():
    recipe = "agents: {a: {role: r, goal: g}}\nx0: &x0 [{agent: a, action: x}]\n"
    recipe += "".join(f"x{n}: &x{n} [{{parallel: *x{n - 1}}}, {{parallel: *x{n - 1}}}]\n" for n in range(1, 40))
    assert RecipeOptimizer()._problems_in_answer(recipe + "steps: *x39", recipe + "steps: *x39") == []


def test_both_checks_know_the_same_step_forms():
    from praisonai_code.cli.features import yaml_utils

    assert recipe_optimizer._STEP_FORMS == yaml_utils.STEP_FORMS


def test_a_recipe_that_is_a_number_takes_a_complete_answer(tmp_path, monkeypatch):
    assert _apply(tmp_path, monkeypatch, "42", yaml.dump(TWO))[0] is True


def test_an_edit_made_during_the_optimization_is_kept(tmp_path, monkeypatch, caplog):
    recipe = tmp_path / "agents.yaml"
    recipe.write_text(yaml.dump(TWO))
    optimizer = RecipeOptimizer()

    def complete(*args, **kwargs):
        recipe.write_text("# edited by hand")
        return yaml.dump(TWO)

    monkeypatch.setattr(optimizer, "_complete", complete)
    assert optimizer.apply_improvements(tmp_path, ["x"]) is False
    assert recipe.read_text() == "# edited by hand"
    assert "was not changed" in caplog.text


def test_a_manager_that_the_model_adds_is_dropped(tmp_path, monkeypatch):
    added = {**TWO, "process": "hierarchical", "manager_llm": "m"}
    applied, written = _apply(tmp_path, monkeypatch, yaml.dump(TWO), yaml.dump(added))
    data = yaml.safe_load(written)
    assert applied
    assert "process" not in data and "manager_llm" not in data
