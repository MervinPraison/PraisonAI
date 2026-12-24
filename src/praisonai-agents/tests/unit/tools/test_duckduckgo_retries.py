"""internet_search must honour its ``retries`` argument."""

import sys
import types
from unittest.mock import patch

import pytest

from praisonaiagents.tools import duckduckgo_tools


@pytest.fixture
def failing_ddgs(monkeypatch):
    calls = []

    class FakeDDGS:
        def text(self, query, max_results=5):
            calls.append(query)
            raise RuntimeError("rate limited")

    monkeypatch.setitem(sys.modules, "ddgs", types.SimpleNamespace(DDGS=FakeDDGS))
    monkeypatch.setattr(duckduckgo_tools.util, "find_spec", lambda name: object())
    with patch("praisonaiagents.utils.resilience.time.sleep") as sleep:
        yield calls, sleep


@pytest.mark.parametrize("retries", [0, 1, 5])
def test_retries_argument_controls_attempts(failing_ddgs, retries):
    calls, sleep = failing_ddgs
    result = duckduckgo_tools.internet_search("python", retries=retries)

    assert "error" in result[0]
    assert len(calls) == retries + 1
    assert sleep.call_count == retries


def test_default_retries_unchanged(failing_ddgs):
    calls, _ = failing_ddgs
    duckduckgo_tools.internet_search("python")
    assert len(calls) == duckduckgo_tools.MAX_RETRIES + 1


@pytest.mark.parametrize("retries, attempts", [
    (None, duckduckgo_tools.MAX_RETRIES + 1),
    (50, duckduckgo_tools.RETRIES_LIMIT + 1),
    (-1, 1),
])
def test_retries_outside_the_range(failing_ddgs, retries, attempts):
    calls, _ = failing_ddgs
    duckduckgo_tools.internet_search("python", retries=retries)
    assert len(calls) == attempts
