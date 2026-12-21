"""``resolve_provider()`` must scan installed entry points at most once (#7936)."""

import pytest

from praisonaiagents.llm import model_providers


class _FakeEntryPoint:
    def __init__(self, name, matcher=None, broken=False):
        self.name = name
        self._matcher = matcher
        self._broken = broken

    def load(self):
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
    monkeypatch.setattr(model_providers, "_entry_point_matchers_cache", None)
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
    monkeypatch.setattr(model_providers, "_entry_point_matchers_cache", None)

    assert model_providers.resolve_provider("claude-sonnet-4-6") == "anthropic"
    assert model_providers.resolve_provider("gpt-4o") == "openai"
    assert len(calls) == 1
