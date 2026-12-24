"""Core contract for the planned-restart notice (Issue #8066)."""

from praisonaiagents.gateway import DrainNotice, EventType, GatewayCloseCode, GatewayEvent


def test_wire_values():
    assert EventType.GATEWAY_DRAINING.value == "gateway_draining"
    assert GatewayCloseCode.RESTARTING.value == "restarting"


def test_round_trip_through_event():
    notice = DrainNotice(reason="deploy", resume_after_ms=15_000, deadline_ms=1)
    frame = GatewayEvent(type=EventType.GATEWAY_DRAINING, data=notice.to_dict()).to_dict()
    assert frame["type"] == "gateway_draining"
    assert DrainNotice.from_dict(frame["data"]) == notice


def test_from_dict_is_lenient():
    assert DrainNotice.from_dict(None) == DrainNotice()
    parsed = DrainNotice.from_dict(
        {"phase": "suspended", "resume_after_ms": "bad", "deadline_ms": -5}
    )
    assert parsed.phase == "suspended"
    assert parsed.resume_after_ms is None
    assert parsed.deadline_ms is None
    assert DrainNotice.from_dict({"resume_after_ms": True}).resume_after_ms is None
