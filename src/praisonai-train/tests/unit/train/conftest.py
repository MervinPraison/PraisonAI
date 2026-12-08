"""Unit tests never read the developer's machine: the trainer's free-disk
preflight (10 GB floor) sees a roomy disk unless a test sets its own value.
Without this, three validate_config tests failed on a laptop with 7.5 GB free."""
import collections
import shutil

import pytest

_Usage = collections.namedtuple("_Usage", "total used free")


@pytest.fixture(autouse=True)
def _roomy_disk(monkeypatch):
    roomy = _Usage(10_000 * 2 ** 30, 0, 10_000 * 2 ** 30)
    monkeypatch.setattr(shutil, "disk_usage", lambda *_a, **_k: roomy)
