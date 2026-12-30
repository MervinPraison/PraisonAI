"""An unknown task field warns like an unknown agent field (#8800)."""
from types import SimpleNamespace

import pytest

from praisonai.agents_generator import _normalize_yaml_config
from praisonai.config.validator import ConfigValidator

# Read by CrewAIAdapter or YAMLWorkflowParser, but not declared in TaskConfig.
RUNTIME_KEYS = [
    "callback", "config", "create_directory", "human_input", "output_json", "output_pydantic",
    "guardrail", "max_retries", "on_error", "retry_delay", "skip_on_failure",
]


def _validate(config, strict=False):
    resolver = SimpleNamespace(resolve=lambda name: object())
    return ConfigValidator(tool_resolver=resolver).validate_config(config, strict=strict)


def _config(form, **fields):
    """A config with one task, declared in the given place."""
    agent = {"role": "Researcher", "goal": "g", "backstory": "b"}
    task = {"description": "d", **fields}
    if form == "tasks":
        return {"roles": {"researcher": agent}, "tasks": [{"agent": "researcher", **task}]}
    return {form: {"researcher": {**agent, "tasks": {"t1": task}}}}


@pytest.mark.parametrize("form, path", [
    ("roles", "roles.researcher.tasks.t1"),
    ("agents", "agents.researcher.tasks.t1"),
    ("tasks", "tasks.0"),
])
def test_misspelled_task_field_warns_and_fails_strict(form, path):
    message = f"{path}: Unknown field 'expected_ouput'. This field will be ignored."

    result = _validate(_config(form, expected_ouput="a report"))
    assert result.valid
    assert result.warnings == [message]

    strict = _validate(_config(form, expected_ouput="a report"), strict=True)
    assert not strict.valid
    assert strict.errors == [f"[strict mode] {message}"]


@pytest.mark.parametrize("form", ["roles", "agents", "tasks"])
def test_known_task_fields_do_not_warn(form):
    declared = {
        "agent": "researcher", "expected_output": "o", "tools": ["t"], "context": [],
        "output_file": "f", "async_execution": False, "condition": "c",
    }
    fields = {**declared, "name": "n", **dict.fromkeys(RUNTIME_KEYS)}

    result = _validate(_config(form, **fields), strict=True)
    assert result.valid, result.errors


def test_named_list_task_stays_valid_after_normalization():
    # A run moves ``tasks:`` entries under their agent before it validates them.
    config = _normalize_yaml_config(_config("tasks", name="t1"), strict=True)
    assert config["roles"]["researcher"]["tasks"]["t1"]["name"] == "t1"

    result = _validate(config, strict=True)
    assert result.valid, result.errors


def test_agent_and_task_fields_are_not_interchangeable():
    config = _config("roles", backstory="b")
    config["roles"]["researcher"]["expected_output"] = "o"

    warnings = _validate(config).warnings
    assert [w.split(". ")[0] for w in warnings] == [
        "roles.researcher: Unknown field 'expected_output'",
        "roles.researcher.tasks.t1: Unknown field 'backstory'",
    ]


@pytest.mark.parametrize("tasks", [None, {}])
def test_empty_tasks_do_not_warn(tasks):
    config = _config("roles")
    config["roles"]["researcher"]["tasks"] = tasks
    config["tasks"] = None

    result = _validate(config, strict=True)
    assert result.valid, result.errors
