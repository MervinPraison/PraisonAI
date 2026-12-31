"""The ``instructions`` -> ``backstory`` YAML fallback applies to every agent shape (#6714)."""

import pytest

from praisonai.agents_generator import _normalize_yaml_config


@pytest.mark.parametrize(
    "config, bucket, key",
    [
        ({"agents": [{"name": "writer", "instructions": "Write well."}]}, "agents", "writer"),
        ({"agents": {"writer": {"instructions": "Write well."}}}, "agents", "writer"),
        ({"roles": [{"name": "writer", "instructions": "Write well."}]}, "roles", "writer"),
        ({"roles": {"writer": {"instructions": "Write well."}}}, "roles", "writer"),
    ],
)
def test_instructions_fill_backstory(config, bucket, key):
    normalized = _normalize_yaml_config(config, strict=False)
    assert normalized[bucket][key]["backstory"] == "Write well."


def test_explicit_backstory_is_kept_for_roles_list():
    config = {"roles": [{"name": "writer", "instructions": "Write well.", "backstory": "Veteran editor."}]}
    normalized = _normalize_yaml_config(config, strict=False)
    assert normalized["roles"]["writer"]["backstory"] == "Veteran editor."


def test_duplicate_agent_name_keeps_the_entry_that_used_the_suffix():
    # The third entry's duplicate suffix (writer__dup_2) is already taken by
    # the second entry, so suffixing once would silently overwrite it.
    config = {"agents": [
        {"name": "writer", "instructions": "First."},
        {"name": "writer__dup_2", "instructions": "Second."},
        {"name": "writer", "instructions": "Third."},
    ]}
    agents = _normalize_yaml_config(config, strict=False)["agents"]
    assert len(agents) == 3
    assert agents["writer"]["instructions"] == "First."
    assert agents["writer__dup_2"]["instructions"] == "Second."
    assert agents["writer__dup_3"]["instructions"] == "Third."


def test_duplicate_task_name_keeps_the_task_that_used_the_suffix():
    config = {
        "agents": {"writer": {"role": "Writer"}},
        "tasks": [
            {"name": "draft", "agent": "writer", "description": "First."},
            {"name": "draft__dup_2", "agent": "writer", "description": "Second."},
            {"name": "draft", "agent": "writer", "description": "Third."},
        ],
    }
    tasks = _normalize_yaml_config(config, strict=False)["roles"]["writer"]["tasks"]
    assert len(tasks) == 3
    assert tasks["draft"]["description"] == "First."
    assert tasks["draft__dup_2"]["description"] == "Second."
    assert tasks["draft__dup_3"]["description"] == "Third."


def test_plain_duplicate_name_keeps_its_existing_suffix():
    config = {"agents": [
        {"name": "writer", "instructions": "First."},
        {"name": "writer", "instructions": "Second."},
    ]}
    agents = _normalize_yaml_config(config, strict=False)["agents"]
    assert list(agents) == ["writer", "writer__dup_1"]


@pytest.mark.parametrize("bucket", ["agents", "roles"])
def test_top_level_task_reaches_an_agent_with_an_empty_body(bucket):
    # ``writer:`` with nothing under it loads as None. The validator fills
    # in defaults for that shape, so the task must not be dropped as
    # referencing an unknown agent.
    config = {
        bucket: {"writer": None},
        "tasks": [{"name": "draft", "agent": "writer", "description": "Write."}],
    }
    tasks = _normalize_yaml_config(config, strict=False)["roles"]["writer"]["tasks"]
    assert tasks["draft"]["description"] == "Write."


@pytest.mark.parametrize("bucket", ["agents", "roles"])
@pytest.mark.parametrize("body", [None, {}, {"role": "Writer"}])
def test_grafted_empty_agent_gets_role_and_goal_defaults(bucket, body):
    # The grafted agent is promoted to ``roles``, where the shorthand
    # defaults no longer run; without them validation rejects the run
    # for missing role/goal even though the task survived.
    config = {
        bucket: {"writer": body},
        "tasks": [{"name": "draft", "agent": "writer", "description": "Write."}],
    }
    writer = _normalize_yaml_config(config, strict=False)["roles"]["writer"]
    assert writer["role"] == "Writer"
    assert writer["goal"]
    assert writer["backstory"]
    assert writer["tasks"]["draft"]["description"] == "Write."


def test_validate_accepts_a_task_targeted_empty_role():
    # ``praisonai validate`` must accept the roles form the run accepts.
    from praisonai.config.validator import ConfigValidator

    result = ConfigValidator().validate_yaml_string(
        "roles:\n  writer:\ntasks:\n  - name: draft\n    agent: writer\n"
        "    description: Write.\n"
    )
    assert result.valid, result.errors


@pytest.mark.parametrize("agent", ["[]", "{}"])
def test_validate_reports_a_non_string_task_agent_instead_of_raising(agent):
    from praisonai.config.validator import ConfigValidator

    result = ConfigValidator().validate_yaml_string(
        f"roles:\n  writer:\ntasks:\n  - agent: {agent}\n    description: Write.\n"
    )
    assert not result.valid
    assert result.errors


@pytest.mark.parametrize("bucket", ["agents", "roles"])
def test_top_level_task_reaches_an_agent_with_an_empty_tasks_section(bucket):
    # An empty ``tasks:`` section loads as None, which the schema accepts
    # (``tasks`` is optional); grafting a top-level task onto it must not
    # raise TypeError.
    config = {
        bucket: {"writer": {"role": "Writer", "tasks": None}},
        "tasks": [{"name": "draft", "agent": "writer", "description": "Write."}],
    }
    tasks = _normalize_yaml_config(config, strict=False)["roles"]["writer"]["tasks"]
    assert tasks["draft"]["description"] == "Write."


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_backstory_falls_back_to_instructions(empty):
    config = {"agents": {"writer": {"instructions": "Write well.", "backstory": empty}}}
    normalized = _normalize_yaml_config(config, strict=False)
    assert normalized["agents"]["writer"]["backstory"] == "Write well."


def test_empty_backstory_does_not_leave_a_none_goal_in_defaults():
    from praisonai.agents_generator import _agent_with_defaults

    filled = _agent_with_defaults("writer", {"instructions": "Write well.", "backstory": None})
    assert filled["backstory"] == "Write well."
    assert filled["goal"] == "Write well."


def test_empty_instructions_do_not_block_the_default_backstory():
    from praisonai.agents_generator import _agent_with_defaults

    config = {"agents": {"writer": {"instructions": None}}}
    normalized = _normalize_yaml_config(config, strict=False)
    assert normalized["agents"]["writer"].get("backstory") is None
    filled = _agent_with_defaults("writer", normalized["agents"]["writer"])
    assert filled["backstory"] == "You are a Writer"
    assert filled["goal"] == "Complete the assigned task"


def test_existing_agent_tasks_are_kept_when_grafting_top_level_tasks():
    config = {
        "roles": {"writer": {"role": "Writer", "tasks": {"outline": {"description": "First."}}}},
        "tasks": [{"name": "draft", "agent": "writer", "description": "Second."}],
    }
    tasks = _normalize_yaml_config(config, strict=False)["roles"]["writer"]["tasks"]
    assert tasks["outline"]["description"] == "First."
    assert tasks["draft"]["description"] == "Second."


def test_task_for_a_truly_unknown_agent_is_still_skipped():
    config = {
        "agents": {"writer": {"role": "Writer"}},
        "tasks": [{"name": "draft", "agent": "editor", "description": "Write."}],
    }
    normalized = _normalize_yaml_config(config, strict=False)
    assert "tasks" not in normalized["roles"]["writer"]
    with pytest.raises(ValueError, match="unknown agent"):
        _normalize_yaml_config(
            {
                "agents": {"writer": {"role": "Writer"}},
                "tasks": [{"name": "draft", "agent": "editor", "description": "Write."}],
            },
            strict=True,
        )


@pytest.mark.parametrize("empty", [None, ""])
def test_empty_task_name_falls_back_to_its_position(empty):
    # Like an unnamed agent, a task whose ``name:`` is empty gets the
    # positional name instead of a None/"" key.
    config = {
        "agents": {"writer": {"role": "Writer"}},
        "tasks": [{"name": empty, "agent": "writer", "description": "Write."}],
    }
    tasks = _normalize_yaml_config(config, strict=False)["roles"]["writer"]["tasks"]
    assert list(tasks) == ["task_0"]
    assert tasks["task_0"]["description"] == "Write."
