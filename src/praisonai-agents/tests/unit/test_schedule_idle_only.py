"""Core contract for the scheduler's ``idle_only`` session-activity gate."""

import pytest

from praisonaiagents.scheduler.due import is_session_idle
from praisonaiagents.scheduler.models import DeliveryTarget, ScheduleJob
from praisonaiagents.scheduler.protocols import SessionActivityProtocol


class Probe:
    def __init__(self, busy=False, gap=None):
        self.busy, self.gap, self.asked = busy, gap, []

    def is_session_busy(self, session_id):
        self.asked.append(session_id)
        return self.busy

    def seconds_since_activity(self, session_id):
        return self.gap


def job(**overrides):
    fields = dict(
        name="digest", message="hi", idle_only=True,
        delivery=DeliveryTarget(channel="telegram", channel_id="1", session_id="live"),
    )
    fields.update(overrides)
    return ScheduleJob(**fields)


def test_probe_satisfies_protocol():
    assert isinstance(Probe(), SessionActivityProtocol)


@pytest.mark.parametrize("j, probe, expected", [
    (job(), Probe(busy=True), False),
    (job(), Probe(gap=59.0), False),
    (job(), Probe(gap=60.0), True),
    (job(), Probe(gap=None), True),
    (job(idle_threshold_seconds=120), Probe(gap=90.0), False),
    (job(idle_threshold_seconds=0), Probe(gap=0.0), True),
    (job(idle_only=False), Probe(busy=True), True),
    (job(delivery=None), Probe(busy=True), True),
    (job(), None, True),
])
def test_is_session_idle(j, probe, expected):
    assert is_session_idle(j, probe) is expected


def test_probe_receives_delivery_session_id():
    probe = Probe()
    is_session_idle(job(), probe)
    assert probe.asked == ["live"]


def test_round_trip_and_default_payload_unchanged():
    restored = ScheduleJob.from_dict(job(idle_threshold_seconds=120).to_dict())
    assert restored.idle_only is True
    assert restored.idle_threshold_seconds == 120.0

    plain = ScheduleJob(name="plain").to_dict()
    assert "idle_only" not in plain
    assert "idle_threshold_seconds" not in plain


def test_yaml_style_dict_coerces_threshold():
    restored = ScheduleJob.from_dict({"name": "d", "idle_only": True, "idle_threshold_seconds": "90"})
    assert restored.idle_threshold_seconds == 90.0


@pytest.mark.parametrize("value,enabled", [("false", False), ("true", True), (False, False)])
def test_persisted_switch(value, enabled):
    assert ScheduleJob.from_dict({"idle_only": value}).idle_only is enabled


@pytest.mark.parametrize("value", [-1, float("inf"), float("nan"), True, "oops"])
def test_invalid_threshold(value):
    with pytest.raises(ValueError):
        job(idle_threshold_seconds=value)
