"""What ``CredentialStore`` leaves on disk after a save (DUP-TOOL-05)."""

import os
import stat

import pytest

from praisonai_code.cli.configuration.credentials import (
    AUTH_CONTENT_ENV,
    CredentialStore,
)

EXPECTED = r"""{
  "openai": {
    "api_key": "sk-x",
    "base_url": null,
    "model": null,
    "auth_method": "apikey",
    "note": "caf\u00e9"
  }
}"""

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv(AUTH_CONTENT_ENV, raising=False)
    return CredentialStore(credentials_path=tmp_path / "new" / "credentials.json")


def _save(store):
    store.store_credential("openai", "sk-x", note="café")


def _text(path):
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def test_saved_text(store):
    _save(store)
    assert _text(store.credentials_path) == EXPECTED
    assert os.listdir(store.credentials_path.parent) == ["credentials.json"]


@posix_only
@pytest.mark.parametrize("umask", [0o000, 0o022, 0o277])
def test_saved_file_is_owner_read_write_only(store, umask):
    previous = os.umask(0o022)
    try:
        store.credentials_path.parent.mkdir(parents=True)
        store.credentials_path.write_text("{}")
        os.chmod(store.credentials_path, 0o644)
        os.umask(umask)
        store._write_credentials({})
    finally:
        os.umask(previous)
    assert stat.S_IMODE(store.credentials_path.stat().st_mode) == 0o600


def test_unserialisable_value_keeps_the_old_file(store):
    _save(store)
    with pytest.raises(TypeError):
        store.store_credential("other", "sk-x", note={1})
    assert _text(store.credentials_path) == EXPECTED
    assert os.listdir(store.credentials_path.parent) == ["credentials.json"]


def test_env_blob_save_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv(AUTH_CONTENT_ENV, "{}")
    store = CredentialStore(credentials_path=tmp_path / "new" / "credentials.json")
    _save(store)
    assert os.listdir(tmp_path) == []


def test_flushed_to_disk_before_replace(store, monkeypatch):
    calls = []
    replace = os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append("fsync"))
    monkeypatch.setattr(os, "replace", lambda *a: (calls.append("replace"), replace(*a)))
    _save(store)
    assert calls == ["fsync", "replace"]


def test_interrupted_save_leaves_no_temporary_file(store, monkeypatch):
    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(KeyboardInterrupt):
        _save(store)
    assert os.listdir(store.credentials_path.parent) == []
