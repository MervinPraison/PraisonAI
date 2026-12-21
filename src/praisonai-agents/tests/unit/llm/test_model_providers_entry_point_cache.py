"""``resolve_provider()`` must scan installed entry points at most once (#7936)."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, RLock

import pytest

from praisonaiagents.llm import model_providers


class _FakeEntryPoint:
    def __init__(self, name, matcher=None, broken=False):
        self.name = name
        self._matcher = matcher
        self._broken = broken
        self.loads = 0

    def load(self):
        self.loads += 1
        if self._broken:
            raise ImportError("broken plugin")
        return self._matcher


@pytest.fixture
def scan_counter(monkeypatch):
    import importlib.metadata as metadata

    calls = []
    eps = [
        _FakeEntryPoint("broken", broken=True),
        _FakeEntryPoint("acme", lambda model: model.startswith("acme-")),
    ]

    def fake_entry_points(group=None):
        calls.append(group)
        return eps if group == "praisonaiagents.model_providers" else []

    monkeypatch.setattr(metadata, "entry_points", fake_entry_points)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)
    return calls


def test_entry_points_are_scanned_once_across_resolutions(scan_counter):
    for _ in range(5):
        assert model_providers.resolve_provider("acme-chat") == "acme"
        assert model_providers.resolve_provider("gpt-4o-mini") == "openai"
    assert scan_counter == ["praisonaiagents.model_providers"]


def test_broken_plugin_is_skipped_and_plugin_precedence_kept(scan_counter):
    matchers = model_providers._entry_point_matchers()
    assert [name for name, _ in matchers] == ["acme"]
    assert model_providers.resolve_provider("acme-chat") == "acme"


def test_failed_scan_is_cached_and_falls_back_to_builtins(monkeypatch):
    import importlib.metadata as metadata

    calls = []

    def failing_entry_points(group=None):
        calls.append(group)
        raise RuntimeError("bad metadata")

    monkeypatch.setattr(metadata, "entry_points", failing_entry_points)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)

    assert model_providers.resolve_provider("claude-sonnet-4-6") == "anthropic"
    assert model_providers.resolve_provider("gpt-4o") == "openai"
    assert len(calls) == 1


def test_first_match_does_not_load_later_plugins(monkeypatch):
    import importlib.metadata as metadata

    first = _FakeEntryPoint("override", lambda model: model == "gpt-4o")
    later = _FakeEntryPoint("unused", lambda model: True)
    monkeypatch.setattr(metadata, "entry_points", lambda **kwargs: (first, later))
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)

    assert model_providers.resolve_provider("gpt-4o") == "override"
    assert first.loads == 1
    assert later.loads == 0


def test_concurrent_first_calls_share_one_scan(monkeypatch):
    import importlib.metadata as metadata

    scan_started = Event()
    second_attempted_lock = Event()
    scan_can_finish = Event()
    calls = []
    lock = RLock()
    attempts = []

    class ObservedLock:
        def __enter__(self):
            attempts.append(None)
            if len(attempts) == 2:
                second_attempted_lock.set()
            lock.acquire()

        def __exit__(self, exc_type, exc_value, traceback):
            lock.release()

    def entry_points(group):
        calls.append(group)
        scan_started.set()
        if not scan_can_finish.wait(5):
            raise AssertionError("metadata scan timed out")
        return ()

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)
    monkeypatch.setattr(model_providers, "_entry_points_lock", ObservedLock())

    with ThreadPoolExecutor(max_workers=2) as workers:
        try:
            first = workers.submit(model_providers.resolve_provider, "gpt-4o")
            assert scan_started.wait(5)
            second = workers.submit(model_providers.resolve_provider, "claude-sonnet-4-6")
            assert second_attempted_lock.wait(5)
        finally:
            scan_can_finish.set()
        assert first.result(timeout=5) == "openai"
        assert second.result(timeout=5) == "anthropic"

    assert calls == ["praisonaiagents.model_providers"]


def test_metadata_finder_can_reenter_provider_resolution(monkeypatch):
    import importlib.metadata as metadata

    inner = []

    def entry_points(group):
        inner.append(model_providers.resolve_provider("gpt-4o"))
        return (_FakeEntryPoint("acme", lambda model: model.startswith("acme-")),)

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)
    assert model_providers.resolve_provider("acme-chat") == "acme"
    assert inner == ["openai"]
