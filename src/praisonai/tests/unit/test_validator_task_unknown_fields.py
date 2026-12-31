"""A misspelled task field warns like a misspelled agent field (#8800)."""

from praisonai.config.validator import ConfigValidator


class _Resolver:
    def resolve(self, name):
        return object()


def _validator():
    return ConfigValidator(tool_resolver=_Resolver())


def _agent(tasks=None):
    agent = {"role": "Researcher", "goal": "g", "backstory": "b"}
    if tasks is not None:
        agent["tasks"] = tasks
    return agent


def test_nested_task_typo_warns():
    config = {"roles": {"researcher": _agent(
        {"t1": {"description": "d", "expected_ouput": "a report"}})}}
    result = _validator().validate_config(config)
    assert result.valid
    assert result.warnings == [
        "roles.researcher.tasks.t1: Unknown field 'expected_ouput'. "
        "This field will be ignored."
    ]


def test_nested_task_typo_fails_strict():
    config = {"roles": {"researcher": _agent(
        {"t1": {"description": "d", "expected_ouput": "a report"}})}}
    result = _validator().validate_config(config, strict=True)
    assert not result.valid
    assert any("expected_ouput" in error for error in result.errors)


def test_top_level_task_typo_warns():
    config = {
        "roles": {"researcher": _agent()},
        "tasks": [{"description": "d", "agent": "researcher",
                   "expected_ouput": "a report"}],
    }
    result = _validator().validate_config(config)
    assert result.warnings == [
        "tasks[0]: Unknown field 'expected_ouput'. "
        "This field will be ignored."
    ]


def test_agents_section_nested_task_typo_warns():
    config = {"agents": {"researcher": _agent(
        {"t1": {"description": "d", "outpt_file": "out.md"}})}}
    result = _validator().validate_config(config)
    assert result.warnings == [
        "agents.researcher.tasks.t1: Unknown field 'outpt_file'. "
        "This field will be ignored."
    ]


def test_known_task_fields_do_not_warn():
    # Schema fields plus the keys the framework adapters read from a task.
    task = {
        "name": "t1",
        "description": "d",
        "expected_output": "a report",
        "tools": [],
        "context": [],
        "output_file": "out.md",
        "async_execution": False,
        "condition": "x",
        "config": {},
        "output_json": None,
        "output_pydantic": None,
        "callback": None,
        "human_input": False,
        "create_directory": False,
    }
    config = {"roles": {"researcher": _agent({"t1": task})}}
    result = _validator().validate_config(config, strict=True)
    assert result.valid, result.errors
    assert result.warnings == []


def test_workflow_task_fields_are_known_only_in_a_workflow():
    fields = {
        "action": "d", "guardrail": "short", "max_retries": 2,
        "on_error": "continue", "retry_delay": 1, "skip_on_failure": False,
    }
    task = {"description": "d", **fields}
    under_a_role = {"roles": {"researcher": _agent({"t1": task})}}
    as_a_list = {"roles": {"researcher": _agent({})}, "tasks": [{"agent": "researcher", **task}]}
    for config in (under_a_role, as_a_list):
        workflow = {"process": "workflow", "workflow": {"planning": False}, **config}
        result = _validator().validate_config(workflow, strict=True)
        assert result.valid, result.errors

        # A team checks the guardrail too, but it ignores the other workflow keys.
        team = _validator().validate_config(config, strict=True)
        assert not any("'guardrail'" in error for error in team.errors)
        assert any("'on_error'" in error for error in team.errors)

        # A workflow with steps of its own never reads the tasks.
        steps = [{"agent": "researcher", "action": "go"}]
        ignored = _validator().validate_config({**workflow, "steps": steps}, strict=True)
        assert not ignored.valid
        assert any("'guardrail'" in error for error in ignored.errors)
