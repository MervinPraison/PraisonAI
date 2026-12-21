"""Schedule store keys in ~/.praisonai/config.yaml must not warn as unknown."""

from praisonai_code.cli.configuration.resolver import validate_config_data


def test_validate_accepts_schedule_store_keys():
    data = {
        "schedules": {"job-a": {"name": "job-a"}},
        "scheduler": {"timezone": "UTC"},
        "job_state": {"job-a": {"cursor": 1}},
    }
    messages = validate_config_data(data, source="test-config.yaml")
    assert messages == []


def test_validate_still_warns_schedule_typo():
    data = {"schedule": {"job": {}}}
    messages = validate_config_data(data, source="test-config.yaml")
    assert len(messages) == 1
    assert "schedule" in messages[0]
