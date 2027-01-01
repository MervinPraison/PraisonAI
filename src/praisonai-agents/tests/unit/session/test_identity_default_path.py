"""FileIdentityResolver resolves its default path when it is constructed."""

from __future__ import annotations

import pytest

from praisonaiagents import paths


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "praisonai-home"
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.delenv("PRAISONAI_IDENTITY_PATH", raising=False)
    monkeypatch.chdir(tmp_path)
    paths._clear_cache()
    yield home
    paths._clear_cache()


def test_default_path_follows_praisonai_home(isolated_home, tmp_path):
    from praisonaiagents.session.identity import FileIdentityResolver

    resolver = FileIdentityResolver()
    resolver.link("telegram", "12345", "alice")

    assert (isolated_home / "identity.json").is_file()
    assert not (tmp_path / "user" / ".praisonai" / "identity.json").exists()
    assert FileIdentityResolver().resolve("telegram", "12345") == "alice"


def test_identity_path_env_set_after_import_is_used(
    isolated_home, tmp_path, monkeypatch
):
    from praisonaiagents.session.identity import FileIdentityResolver

    target = tmp_path / "links" / "identity.json"
    monkeypatch.setenv("PRAISONAI_IDENTITY_PATH", str(target))
    FileIdentityResolver().link("discord", "snowflake-1", "alice")

    assert target.is_file()
    assert not (isolated_home / "identity.json").exists()


def test_default_path_without_praisonai_home_matches_bot_resolver(
    isolated_home, tmp_path, monkeypatch
):
    from praisonaiagents.session.identity import FileIdentityResolver

    # XDG_DATA_HOME must not move the file away from where the bot looks.
    monkeypatch.delenv("PRAISONAI_HOME")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    paths._clear_cache()
    FileIdentityResolver().link("telegram", "12345", "alice")

    assert (tmp_path / "user" / ".praisonai" / "identity.json").is_file()
