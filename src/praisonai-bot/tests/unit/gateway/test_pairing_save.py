"""What ``PairingStore`` leaves on disk after a save (DUP-TOOL-05)."""

import os
import stat

import pytest

from praisonai_bot.gateway.pairing import PairedChannel, PairingStore

EXPECTED = r"""{
  "paired": [
    {
      "channel_id": "C1",
      "channel_type": "slack",
      "paired_at": 1.5,
      "label": "caf\u00e9"
    }
  ],
  "pending": []
}"""


def _pair(store, label="café"):
    store._paired[("C1", "slack")] = PairedChannel("C1", "slack", 1.5, label)


def _text(path):
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


@pytest.fixture
def store(tmp_path):
    return PairingStore(store_dir=str(tmp_path / "gateway"), secret="test-secret")


@pytest.fixture
def path(tmp_path):
    return tmp_path / "gateway" / "pairing.json"


def test_saved_text(store, path):
    _pair(store)
    store._save()
    assert _text(path) == EXPECTED
    assert not [n for n in os.listdir(path.parent) if n.endswith(".tmp")]


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_saved_file_is_owner_read_write_only(store, path):
    path.write_text("{}")
    os.chmod(path, 0o644)
    store._save()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_unserialisable_value_keeps_the_old_file(store, path):
    _pair(store)
    store._save()
    before = sorted(os.listdir(path.parent))
    _pair(store, label={1})
    with pytest.raises(TypeError):
        store._save()
    assert _text(path) == EXPECTED
    assert sorted(os.listdir(path.parent)) == before


def test_failed_replace_is_logged_not_raised(store, path, monkeypatch, caplog):
    def fail(*args):
        raise OSError("disk full")

    before = sorted(os.listdir(path.parent))
    monkeypatch.setattr(os, "replace", fail)
    store._save()
    assert "Failed to save pairing store: disk full" in caplog.text
    assert sorted(os.listdir(path.parent)) == before


def test_flushed_to_disk_before_replace(store, monkeypatch):
    calls = []
    replace = os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(os, "replace", lambda *a: (calls.append("replace"), replace(*a)))
    store._save()
    assert calls == ["fsync", "replace"]


def test_interrupted_save_leaves_no_temporary_file(store, path, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    before = sorted(os.listdir(path.parent))
    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        store._save()
    assert sorted(os.listdir(path.parent)) == before
