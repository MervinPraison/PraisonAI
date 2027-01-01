"""FileIdentityResolver resolves its default path when it is constructed."""

from __future__ import annotations

import pytest

from praisonaiagents import paths


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    home = tmp_path / "praisonai-home"
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "user"))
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


def test_links_from_the_old_default_file_are_carried_over(isolated_home, tmp_path):
    from praisonaiagents.session.identity import FileIdentityResolver

    legacy = tmp_path / "user" / ".praisonai" / "identity.json"
    legacy.parent.mkdir(parents=True)
    FileIdentityResolver(path=legacy).link("telegram", "12345", "alice")

    resolver = FileIdentityResolver()
    assert resolver.resolve("telegram", "12345") == "alice"
    resolver.link("discord", "snowflake-1", "alice")

    assert (isolated_home / "identity.json").is_file()
    legacy_links = FileIdentityResolver(path=legacy)
    assert legacy_links.resolve("discord", "snowflake-1") == "discord:snowflake-1"


def test_failed_copy_keeps_using_the_old_file(isolated_home, tmp_path, monkeypatch):
    from praisonaiagents.session import identity

    legacy = tmp_path / "user" / ".praisonai" / "identity.json"
    legacy.parent.mkdir(parents=True)
    identity.FileIdentityResolver(path=legacy).link("telegram", "12345", "alice")

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(identity.shutil, "copy2", fail)
    resolver = identity.FileIdentityResolver()

    assert resolver.resolve("telegram", "12345") == "alice"
    assert not (isolated_home / "identity.json").exists()
    assert list(isolated_home.iterdir()) == []


def test_existing_destination_is_not_replaced(isolated_home, tmp_path):
    from praisonaiagents.session.identity import FileIdentityResolver

    legacy = tmp_path / "user" / ".praisonai" / "identity.json"
    legacy.parent.mkdir(parents=True)
    FileIdentityResolver(path=legacy).link("telegram", "12345", "alice")
    FileIdentityResolver(path=isolated_home / "identity.json").link(
        "telegram", "12345", "bob"
    )

    assert FileIdentityResolver().resolve("telegram", "12345") == "bob"


def test_unknown_os_home_does_not_break_praisonai_home(isolated_home, monkeypatch):
    from pathlib import Path

    from praisonaiagents.session.identity import FileIdentityResolver

    def no_home(cls=None):
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.setattr(Path, "home", classmethod(no_home))
    FileIdentityResolver().link("telegram", "12345", "alice")

    assert (isolated_home / "identity.json").is_file()
