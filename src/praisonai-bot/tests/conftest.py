"""Pytest configuration for praisonai-bot package tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BOT_ROOT = Path(__file__).resolve().parents[1]
_MONOREPO_SRC = _BOT_ROOT.parent

for _pkg in ("praisonai-agents", "praisonai-code", "praisonai-bot"):
    _path = str(_MONOREPO_SRC / _pkg)
    if _path not in sys.path:
        sys.path.insert(0, _path)


@pytest.fixture(autouse=True)
def _keep_registered_secrets_per_test():
    """Forget the secrets a test registered, or they mask later tests' output.

    The registry is process-wide: a key such as ``test`` would mask that
    word in every log that follows.
    """
    def registry():
        return getattr(sys.modules.get("praisonaiagents.secrets"), "redaction_values", set())

    before = set(registry())
    yield
    registry().intersection_update(before)
