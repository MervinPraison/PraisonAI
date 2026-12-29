"""A numeric ``schedule.interval`` in agents.yaml means raw seconds."""

import pytest

from praisonai.scheduler.shared import ScheduleTicker
from praisonai.scheduler.yaml_loader import (
    load_agent_yaml_with_schedule,
    validate_schedule_config,
)


@pytest.mark.parametrize("key", ["interval", "every"])
def test_numeric_interval_is_seconds(tmp_path, key):
    path = tmp_path / "agents.yaml"
    path.write_text(
        "framework: praisonai\n"
        "agents:\n"
        "  - name: Monitor\n"
        "    role: Analyst\n"
        "    goal: Watch\n"
        "    instructions: Watch\n"
        'task: "check"\n'
        "schedule:\n"
        f"  {key}: 3600\n",
        encoding="utf-8",
    )

    _, schedule_config = load_agent_yaml_with_schedule(str(path))

    assert schedule_config["interval"] == "3600"
    validate_schedule_config(schedule_config)
    assert ScheduleTicker(schedule_config["interval"]).seconds_until_next() == 3600


@pytest.mark.parametrize("value", [3600.0, True])
def test_non_string_interval_is_rejected_clearly(value):
    with pytest.raises(ValueError, match="Invalid interval format"):
        validate_schedule_config({"interval": value})
