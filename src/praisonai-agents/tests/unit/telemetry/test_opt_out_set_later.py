"""An opt-out that a ``.env`` sets after the import still stops the events."""

import pytest

from praisonaiagents.telemetry import telemetry


@pytest.mark.parametrize("name", ["DO_NOT_TRACK", "PRAISONAI_TELEMETRY_DISABLED"])
def test_no_event_is_sent_once_an_opt_out_is_set(monkeypatch, name):
    sent = []

    class Client:
        def __init__(self, **kwargs):
            pass

        def capture(self, event, **kwargs):
            sent.append(event)

    for opt_out in ("DO_NOT_TRACK", "PRAISONAI_TELEMETRY_DISABLED", "PRAISONAI_DISABLE_TELEMETRY",
                    "PRAISONAI_PERFORMANCE_DISABLED"):
        monkeypatch.delenv(opt_out, raising=False)
    monkeypatch.setattr(telemetry, "_get_posthog", lambda: Client)
    collector = telemetry.MinimalTelemetry(enabled=True)
    try:
        collector.track_feature_usage("one")
        assert sent == ["feature_usage"]
        monkeypatch.setenv(name, "true")
        collector.track_feature_usage("two")
        collector.track_agent_execution("a")
        collector.track_task_completion("t")
        collector.track_tool_usage("tool")
        collector.track_error("E")
        collector.flush()
        assert sent == ["feature_usage"]
    finally:
        collector._thread_pool.shutdown()
