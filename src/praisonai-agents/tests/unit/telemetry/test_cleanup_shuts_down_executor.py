"""cleanup_telemetry_resources() must shut down the shared telemetry thread pool."""

import threading
import time

from praisonaiagents.telemetry import integration


def test_cleanup_waits_for_running_work_and_shuts_down(monkeypatch):
    monkeypatch.setattr(integration, "_telemetry_executor", None)
    monkeypatch.setattr(integration, "_telemetry_queue", None)
    monkeypatch.setenv("PRAISONAI_TELEMETRY_SHUTDOWN_TIMEOUT", "5.0")
    executor = integration._get_telemetry_executor()
    done = threading.Event()
    executor.submit(lambda: (time.sleep(0.2), done.set()))

    integration.cleanup_telemetry_resources()

    assert done.is_set()
    assert executor._shutdown
    assert integration._telemetry_executor is None


def test_cleanup_stops_waiting_at_the_shutdown_timeout(monkeypatch):
    monkeypatch.setattr(integration, "_telemetry_executor", None)
    monkeypatch.setattr(integration, "_telemetry_queue", None)
    monkeypatch.setenv("PRAISONAI_TELEMETRY_SHUTDOWN_TIMEOUT", "0.2")
    executor = integration._get_telemetry_executor()
    release = threading.Event()
    executor.submit(release.wait, 10)

    start = time.monotonic()
    try:
        integration.cleanup_telemetry_resources()
    finally:
        release.set()
    assert time.monotonic() - start < 2
    assert executor._shutdown
