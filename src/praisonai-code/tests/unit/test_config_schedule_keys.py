"""Schedule store keys in config.yaml must not warn as unknown top-level keys."""

from praisonai_code.cli.configuration.resolver import validate_config_data


def test_validate_accepts_schedule_store_keys():
    data = {
        "schedules": {"job-a": {"name": "job-a"}},
        "scheduler": {"timezone": "UTC"},
        "job_state": {"job-a": {"cursor": 1}},
        "migrated_schedules": ["job-a"],
    }
    messages = validate_config_data(data, source="test-config.yaml")
    assert messages == []


def test_validate_still_warns_schedule_typo():
    data = {"schedule": {"job": {}}}
    messages = validate_config_data(data, source="test-config.yaml", strict=False)
    assert len(messages) == 1
    assert "schedule" in messages[0]
