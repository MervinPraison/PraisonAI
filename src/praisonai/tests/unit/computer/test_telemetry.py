"""Unit tests for ComputerTelemetry metrics and EventBus emission."""

from __future__ import annotations

import pytest
from praisonaiagents.bus import EventBus
from praisonai.computer.telemetry import ComputerTelemetry


def test_telemetry_records_all_kpis_and_emits_to_event_bus():
    bus = EventBus()
    received = []
    bus.subscribe(lambda evt: received.append(evt))

    tel = ComputerTelemetry(event_bus=bus, session_id="sess-telemetry-1")
    tel.record_capture_ms(12.0)
    tel.record_capture_ms(18.0)
    tel.record_frame_gate(emitted=True, reason="initial_frame")
    tel.record_frame_gate(emitted=False, reason="static")
    tel.record_frame_gate(emitted=False, reason="static")
    tel.record_frame_gate(emitted=False, reason="busy_rect_suppressed")
    tel.record_a11y_snapshot_ms(7.5)
    tel.record_ttfa_ms(420.0)
    tel.record_stop_ack_ms(15.0)
    tel.record_stale_fence_drop(expected=3, received=2)
    tel.record_ws_reconnect(reason="network_reset")
    tel.record_tokens(120, active=False, duration_s=30.0)  # 240 tok/min idle
    tel.record_tokens(900, active=True, duration_s=60.0)  # 900 tok/min active

    snap = tel.summary()
    assert snap["session_id"] == "sess-telemetry-1"
    assert snap["capture_ms"]["count"] == 2
    assert snap["capture_ms"]["mean"] == pytest.approx(15.0)
    assert snap["frame_gate_drop_pct"] == pytest.approx(75.0)
    assert snap["a11y_snapshot_ms"]["last"] == pytest.approx(7.5)
    assert snap["ttfa_ms"]["last"] == pytest.approx(420.0)
    assert snap["stop_ack_ms"]["last"] == pytest.approx(15.0)
    assert snap["stale_fence_drops"] == 1
    assert snap["ws_reconnect_count"] == 1
    assert snap["tokens_per_min_idle"] == pytest.approx(240.0)
    assert snap["tokens_per_min_active"] == pytest.approx(900.0)

    event_types = [e.type for e in received]
    assert "computer.telemetry.capture_ms" in event_types
    assert "computer.telemetry.frame_gate_drop_pct" in event_types
    assert "computer.telemetry.a11y_snapshot_ms" in event_types
    assert "computer.telemetry.ttfa_ms" in event_types
    assert "computer.telemetry.stop_ack_ms" in event_types
    assert "computer.telemetry.stale_fence_drops" in event_types
    assert "computer.telemetry.ws_reconnect_count" in event_types
    assert "computer.telemetry.tokens_per_min_idle" in event_types
    assert "computer.telemetry.tokens_per_min_active" in event_types
