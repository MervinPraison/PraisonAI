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
