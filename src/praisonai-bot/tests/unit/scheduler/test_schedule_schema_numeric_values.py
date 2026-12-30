"""Numeric ``every`` / ``channel_id`` values in gateway.yaml schedules.

YAML reads ``every: 3600`` and ``channel_id: -1001234567890`` as integers.
The boot loader accepts both, so config validation must not warn that such
a schedule is ignored.
"""

import logging

import pytest
import yaml
from pydantic import ValidationError

GATEWAY_YAML = """
channels:
  telegram:
    token: x
schedules:
  heartbeat:
    agent: personal
    prompt: Check in
    every: 3600
    deliver:
      channel: telegram
      channel_id: -1001234567890
"""


def test_schedule_schema_accepts_numeric_interval_and_chat_id():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    spec = yaml.safe_load(GATEWAY_YAML)["schedules"]["heartbeat"]
    validated = ScheduleConfigSchema(**spec)

    assert validated.every == "3600"
    assert validated.deliver.channel_id == "-1001234567890"


def test_gateway_config_does_not_warn_about_a_schedule_it_loads(caplog):
    from praisonai_bot.bots._config_schema import GatewayConfigSchema
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    data = yaml.safe_load(GATEWAY_YAML)
    with caplog.at_level(logging.WARNING):
        GatewayConfigSchema(**data)

    assert "Ignoring invalid schedule" not in caplog.text
    job = schedule_job_from_config("heartbeat", data["schedules"]["heartbeat"])
    assert job.schedule.every_seconds == 3600
    assert job.delivery.channel_id == "-1001234567890"


def test_boolean_interval_is_still_rejected():
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    with pytest.raises(ValidationError):
        ScheduleConfigSchema(agent="a", prompt="p", every=True)


@pytest.mark.parametrize("every", [0, -1])
def test_non_positive_interval_is_rejected(every):
    from praisonai_bot.bots._config_schema import ScheduleConfigSchema

    with pytest.raises(ValidationError):
        ScheduleConfigSchema(agent="a", prompt="p", every=every)


@pytest.mark.parametrize("every", [0, "0"])
def test_loader_rejects_a_zero_interval(every):
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    with pytest.raises(ValueError):
        schedule_job_from_config("k", {"agent": "a", "prompt": "p", "every": every})


@pytest.mark.parametrize("every", [1, 3600, "3600"])
def test_loader_keeps_raw_seconds_as_an_interval(every):
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    job = schedule_job_from_config("k", {"agent": "a", "prompt": "p", "every": every})
    assert job.schedule.kind == "every"
    assert job.schedule.every_seconds == int(every)


def test_gateway_config_accepts_a_numeric_thread_id(caplog):
    from praisonai_bot.bots._config_schema import GatewayConfigSchema

    data = yaml.safe_load(GATEWAY_YAML)
    data["schedules"]["heartbeat"]["deliver"]["thread_id"] = 42
    with caplog.at_level(logging.WARNING):
        GatewayConfigSchema(**data)

    assert "Ignoring invalid schedule" not in caplog.text


def test_loader_accepts_a_numeric_thread_id_with_session_id():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    spec = yaml.safe_load(GATEWAY_YAML)["schedules"]["heartbeat"]
    spec["deliver"]["thread_id"] = 42
    spec["session_target"] = "main"
    spec["session_id"] = "chat-1"
    job = schedule_job_from_config("heartbeat", spec)

    assert job.session_id == "chat-1"
    assert job.delivery.thread_id == "42"


def test_loader_stores_a_numeric_thread_id_as_a_string():
    from praisonai_bot.scheduler.config_loader import schedule_job_from_config

    spec = yaml.safe_load(GATEWAY_YAML)["schedules"]["heartbeat"]
    spec["deliver"]["thread_id"] = 42
    spec["failure_deliver"] = {"channel": "telegram", "channel_id": -1001234567890, "thread_id": 7}
    job = schedule_job_from_config("heartbeat", spec)

    assert job.delivery.thread_id == "42"
    assert job.failure_delivery.thread_id == "7"
