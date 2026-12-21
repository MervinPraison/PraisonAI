"""``resolve_provider()`` must scan installed entry points at most once (#7936)."""

import os
import signal
import warnings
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


def test_failed_scan_falls_back_then_retries_discovery(monkeypatch):
    import importlib.metadata as metadata

    calls = []

    def entry_points(group):
        calls.append(group)
        if len(calls) == 1:
            raise RuntimeError("temporary metadata failure")
        return (_FakeEntryPoint("acme", lambda model: model.startswith("acme-")),)

    monkeypatch.setattr(metadata, "entry_points", entry_points)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)

    assert model_providers.resolve_provider("claude-sonnet-4-6") == "anthropic"
    assert model_providers.resolve_provider("acme-chat") == "acme"
    assert model_providers.resolve_provider("acme-reason") == "acme"
    assert calls == ["praisonaiagents.model_providers"] * 2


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


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_forked_child_discovers_with_a_fresh_lock(monkeypatch):
    import importlib.metadata as metadata

    initial_lock = RLock()
    monkeypatch.setattr(model_providers, "_entry_points_lock", initial_lock)
    monkeypatch.setattr(model_providers, "_entry_points_cache", None)
    monkeypatch.setattr(model_providers, "_discovering_entry_points", True)
    matcher = _FakeEntryPoint("acme", lambda model: model.startswith("acme-"))
    monkeypatch.setattr(metadata, "entry_points", lambda **kwargs: (matcher,))

    with initial_lock, warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                signal.alarm(5)
                if (
                    model_providers._entry_points_lock is not initial_lock
                    and model_providers.resolve_provider("acme-chat") == "acme"
                ):
                    code = 0
            finally:
                os._exit(code)

    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0
