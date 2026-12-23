"""litellm's stream finalizer must not set context variables on Python 3.11 and older.

Garbage collection can run it inside another ``ContextVar.set()``, which then crashes
the interpreter there.
"""
import sys

import pytest

litellm = pytest.importorskip("litellm")

from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper  # noqa: E402

from praisonaiagents import _logging  # noqa: E402


@pytest.mark.parametrize("version", [(3, 11), (3, 12)])
@pytest.mark.parametrize("correlation", [False, True])
def test_the_finalizer_only_runs_where_it_is_safe_or_needed(monkeypatch, version, correlation):
    ran = []
    monkeypatch.setattr(CustomStreamWrapper, "__del__", lambda self: ran.append(1), raising=False)
    monkeypatch.setattr(litellm, "request_correlation_in_logs", correlation, raising=False)
    monkeypatch.setattr(sys, "version_info", version)
    _logging._guard_litellm_stream_finalizer(litellm)

    CustomStreamWrapper.__del__(object())

    assert bool(ran) is (correlation or version >= (3, 12))
