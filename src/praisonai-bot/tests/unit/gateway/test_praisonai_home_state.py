"""Tests for BOT-20: keeping all gateway/bot state under PRAISONAI_HOME
with a safe, non-destructive one-time legacy copy from ~/.praisonai.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from pathlib import Path

import pytest

from praisonai_bot._paths import (
    LegacyMigrationError,
    is_custom_praisonai_home,
    legacy_praisonai_home,
    migrate_legacy_file,
    migrate_legacy_gateway_state,
    praisonai_home,
    resolve_home_path,
)


@pytest.fixture
def isolated_homes(tmp_path, monkeypatch):
    """Provide an isolated fake HOME (legacy ~/.praisonai) and custom PRAISONAI_HOME."""
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    custom_home = tmp_path / "custom_praisonai"
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    monkeypatch.delenv("PRAISONAI_IDENTITY_PATH", raising=False)
    monkeypatch.delenv("PRAISONAI_OUTBOX_PATH", raising=False)
    monkeypatch.delenv("PRAISONAI_ENV_FILE", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_DB", raising=False)
    monkeypatch.delenv("PRAISONAI_KANBAN_BOARD", raising=False)
    monkeypatch.delenv("WHATSAPP_CREDS_DIR", raising=False)
    return fake_home, fake_home / ".praisonai", custom_home


# ── Shared helper behaviour ──────────────────────────────────────────


def test_praisonai_home_fallback_and_tilde_expansion(isolated_homes, monkeypatch):
    fake_home, legacy_dir, custom_home = isolated_homes

    assert praisonai_home() == legacy_dir
    assert is_custom_praisonai_home() is False

    # Empty / whitespace PRAISONAI_HOME falls back to ~/.praisonai
    monkeypatch.setenv("PRAISONAI_HOME", "   ")
    assert praisonai_home() == legacy_dir
    assert is_custom_praisonai_home() is False

    # Setting PRAISONAI_HOME to ~/.praisonai itself is not "custom"
    monkeypatch.setenv("PRAISONAI_HOME", "~/.praisonai")
    assert praisonai_home() == legacy_dir
    assert is_custom_praisonai_home() is False

    # Tilde expansion to a custom subdir under HOME
    monkeypatch.setenv("PRAISONAI_HOME", "~/my-gateway-home")
    assert praisonai_home() == fake_home / "my-gateway-home"
    assert is_custom_praisonai_home() is True

    # Absolute custom path
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    assert praisonai_home() == custom_home
    assert is_custom_praisonai_home() is True


# ── All gateway & bot state paths honour PRAISONAI_HOME ──────────────


def test_all_gateway_and_bot_state_paths_use_praisonai_home(isolated_homes, monkeypatch):
    _fake_home, _legacy_dir, custom_home = isolated_homes
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    from praisonai_bot.bots._dead_targets import DeadTargetRegistry
    from praisonai_bot.bots._idempotency import hook_db_path
    from praisonai_bot.bots._identity import StoreBackedIdentityResolver
    from praisonai_bot.bots._session import resolve_durable_store_dir
    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter
    from praisonai_bot.bots.delivery import ChannelDirectory
    from praisonai_bot.cli.commands.claw import _resolve_default_app
    from praisonai_bot.cli.commands.gateway import _resolve_outbox_path
    from praisonai_bot.cli.features.gateway import _start_flags_path
    from praisonai_bot.cli.features.onboard import _praison_home
    from praisonai_bot.daemon.launchd import _log_dir
    from praisonai_bot.gateway.auth import save_auth_token_to_env
    from praisonai_bot.gateway.exec_approval import (
        _default_store_path,
        _gateway_state_dir,
    )
    from praisonai_bot.gateway.home_channels import HomeChannelRegistry
    from praisonai_bot.gateway.lifecycle_ledger import default_sentinel_path
    from praisonai_bot.gateway.magic_link import MagicLinkStore
    from praisonai_bot.gateway.pairing import PairingStore
    from praisonai_bot.gateway.port_utils import (
        GatewayPIDLock,
        resolve_state_dir,
        state_lock,
    )
    from praisonai_bot.gateway.preflight import (
        _metrics_baseline_path,
        default_log_path,
        gateway_token_from_env,
    )
    from praisonai_bot.gateway.push_delivery import SqlitePushStore
    from praisonai_bot.kanban.paths import get_kanban_db_path, get_praisonai_home
    from praisonai_bot.scheduler._handoff import outbox_path

    assert resolve_state_dir() == custom_home
    assert GatewayPIDLock().lock_dir == custom_home
    assert state_lock().lock_dir == custom_home
    assert outbox_path() == custom_home / "state" / "gateway_outbox.sqlite"
    assert Path(_resolve_outbox_path(None)) == custom_home / "state" / "gateway_outbox.sqlite"
    assert HomeChannelRegistry()._persist_path == custom_home / "state" / "home_channels.json"
    assert Path(PairingStore()._dir) == custom_home / "gateway"
    assert Path(default_sentinel_path()) == custom_home / "gateway" / "lifecycle.json"
    assert SqlitePushStore().path == custom_home / "state" / "push_delivery.sqlite"
    assert DeadTargetRegistry()._persist_path == custom_home / "state" / "dead_targets.json"
    assert hook_db_path() == custom_home / "state" / "hook_idempotency.sqlite"
    assert StoreBackedIdentityResolver()._path == custom_home / "identity.json"
    assert ChannelDirectory()._persist_path == custom_home / "state" / "channel_directory.json"
    assert ChannelDirectory()._aliases_path == custom_home / "state" / "channel_aliases.json"
    assert resolve_durable_store_dir("telegram") == custom_home / "state" / "telegram"
    assert Path(WhatsAppWebAdapter()._creds_dir) == custom_home / "whatsapp"
    assert get_praisonai_home() == custom_home
    assert get_kanban_db_path() == custom_home / "kanban.db"
    assert _default_store_path() == custom_home / "state" / "gateway" / "approvals.sqlite"
    assert _gateway_state_dir() == custom_home / "state"
    assert MagicLinkStore().storage_path == custom_home / "magic-links.json"
    assert Path(default_log_path()) == custom_home / "logs" / "bot-stderr.log"
    assert Path(_metrics_baseline_path()) == custom_home / "state" / "inbound_metrics_baseline.json"
    assert Path(_log_dir()) == custom_home / "logs"
    assert _resolve_default_app() == custom_home / "claw" / "app.py"
    assert _start_flags_path("127.0.0.1", 8765).parent == custom_home
    assert _praison_home() == custom_home

    # Auth token save + read both use PRAISONAI_HOME/.env
    monkeypatch.delenv("GATEWAY_AUTH_TOKEN", raising=False)
    save_auth_token_to_env("gw_custom_home_token_1234")
    assert (custom_home / ".env").exists()
    assert not (_legacy_dir / ".env").exists()
    assert gateway_token_from_env() == "gw_custom_home_token_1234"


def test_identity_env_var_still_overrides_praisonai_home(isolated_homes, monkeypatch, tmp_path):
    _fake_home, _legacy_dir, custom_home = isolated_homes
    explicit = tmp_path / "explicit_identity.json"
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    monkeypatch.setenv("PRAISONAI_IDENTITY_PATH", str(explicit))

    from praisonai_bot.bots._identity import StoreBackedIdentityResolver

    assert StoreBackedIdentityResolver()._path == explicit


def test_distinct_praisonai_homes_get_independent_state_locks(isolated_homes, monkeypatch, tmp_path):
    from praisonai_bot.gateway.port_utils import state_lock

    home_a = tmp_path / "gw_a"
    home_b = tmp_path / "gw_b"

    monkeypatch.setenv("PRAISONAI_HOME", str(home_a))
    lock_a = state_lock(port=8765)
    lock_a.lock_file.write_text(f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n")

    monkeypatch.setenv("PRAISONAI_HOME", str(home_b))
    lock_b = state_lock(port=8766)
    try:
        assert lock_b.lock_dir == home_b
        assert lock_b.acquire_lock("127.0.0.1", 8766) is True
    finally:
        lock_b.release_lock()


# ── One-time non-destructive legacy migration ────────────────────────


def test_one_time_copy_home_channels_preserves_legacy_and_never_resurrects(
    isolated_homes, monkeypatch
):
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_file = legacy_dir / "state" / "home_channels.json"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {"telegram": {"chat_id": "12345", "thread_id": "7"}}
    legacy_file.write_text(json.dumps(payload), encoding="utf-8")

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    from praisonai_bot.gateway.home_channels import HomeChannelRegistry
    from praisonai_bot.scheduler._standalone_sender import _home_from_registry

    # First access migrates the legacy file into PRAISONAI_HOME
    reg = HomeChannelRegistry()
    target_file = custom_home / "state" / "home_channels.json"
    assert target_file.is_file()
    assert reg.get_home("telegram") == ("12345", "7")
    assert _home_from_registry("telegram") == ("12345", "7")

    # Legacy file is preserved untouched (non-destructive)
    assert legacy_file.is_file()
    assert json.loads(legacy_file.read_text(encoding="utf-8")) == payload

    # One-time guarantee: deleting the file in PRAISONAI_HOME does NOT resurrect legacy data
    target_file.unlink()
    reg_after_delete = HomeChannelRegistry()
    assert not target_file.exists()
    assert reg_after_delete.get_home("telegram") is None


def test_one_time_copy_never_overwrites_existing_target(isolated_homes, monkeypatch):
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_file = legacy_dir / "state" / "home_channels.json"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_text(
        json.dumps({"telegram": {"chat_id": "old-chat", "thread_id": None}}),
        encoding="utf-8",
    )

    target_file = custom_home / "state" / "home_channels.json"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(
        json.dumps({"telegram": {"chat_id": "new-chat", "thread_id": None}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    from praisonai_bot.gateway.home_channels import HomeChannelRegistry

    reg = HomeChannelRegistry()
    assert reg.get_home("telegram") == ("new-chat", None)
    assert json.loads(legacy_file.read_text(encoding="utf-8"))["telegram"]["chat_id"] == "old-chat"


def test_one_time_copy_sqlite_wal_outbox_consistent(isolated_homes, monkeypatch):
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_db = legacy_dir / "state" / "gateway_outbox.sqlite"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)

    # Create a WAL-mode SQLite DB with an uncommitted WAL frame
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, body TEXT)")
    conn.execute("INSERT INTO items (body) VALUES ('queued-before-upgrade')")
    conn.commit()
    try:
        monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
        from praisonai_bot.scheduler._handoff import outbox_path

        migrated = outbox_path()
        assert migrated == custom_home / "state" / "gateway_outbox.sqlite"
        assert migrated.is_file()
        assert legacy_db.is_file()

        # Verify WAL-resident row made it intact into the copied DB
        dst_conn = sqlite3.connect(str(migrated))
        try:
            rows = dst_conn.execute("SELECT body FROM items").fetchall()
        finally:
            dst_conn.close()
        assert rows == [("queued-before-upgrade",)]
    finally:
        conn.close()


def test_one_time_copy_pairing_and_secret_preserves_permissions(isolated_homes, monkeypatch):
    _fake_home, legacy_dir, custom_home = isolated_homes

    # Populate legacy pairing store under ~/.praisonai/gateway
    from praisonai_bot.gateway.pairing import PairingStore

    legacy_store = PairingStore()
    code = legacy_store.generate_code(channel_type="telegram", channel_id="chat-42")
    assert legacy_store.verify_and_pair(code, channel_id="chat-42", channel_type="telegram")
    legacy_secret = legacy_dir / "gateway" / ".gateway_secret"
    assert legacy_secret.is_file()
    expected_secret = legacy_secret.read_bytes()

    # Switch to custom PRAISONAI_HOME; PairingStore migrates pairing.json + .gateway_secret
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    migrated_store = PairingStore()
    assert Path(migrated_store._dir) == custom_home / "gateway"
    assert migrated_store.is_paired("chat-42", "telegram") is True
    copied_secret = custom_home / "gateway" / ".gateway_secret"
    assert copied_secret.is_file()
    assert copied_secret.read_bytes() == expected_secret
    if os.name == "posix":
        assert stat.S_IMODE(copied_secret.stat().st_mode) == 0o600
    # Legacy files remain intact
    assert (legacy_dir / "gateway" / "pairing.json").is_file()
    assert legacy_secret.is_file()


def test_lock_files_are_never_migrated(isolated_homes, monkeypatch):
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_dir.mkdir(parents=True, exist_ok=True)
    (legacy_dir / "gateway.state.pid").write_text(f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n")
    (legacy_dir / "gateway-127_0_0_1-8765.pid").write_text(
        f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n"
    )
    (legacy_dir / "state").mkdir(parents=True, exist_ok=True)
    (legacy_dir / "state" / "dead_targets.json").write_text("{}", encoding="utf-8")

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    copied = migrate_legacy_gateway_state()
    assert "state/dead_targets.json" in copied
    assert not (custom_home / "gateway.state.pid").exists()
    assert not (custom_home / "gateway-127_0_0_1-8765.pid").exists()

    from praisonai_bot.gateway.port_utils import state_lock

    lock = state_lock(port=8765)
    try:
        assert lock.acquire_lock("127.0.0.1", 8765) is True
    finally:
        lock.release_lock()


# ── Security & path containment guards ───────────────────────────────


def test_resolve_and_migrate_reject_path_traversal(isolated_homes, monkeypatch):
    _fake_home, _legacy_dir, custom_home = isolated_homes
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    with pytest.raises(ValueError):
        resolve_home_path("..", "outside.json")
    with pytest.raises(ValueError):
        resolve_home_path("/etc/passwd")

    assert migrate_legacy_file("..", "outside.json") is False


def test_migrate_refuses_symlinks(isolated_homes, monkeypatch, tmp_path):
    _fake_home, legacy_dir, custom_home = isolated_homes
    outside = tmp_path / "secret.txt"
    outside.write_text("do-not-copy", encoding="utf-8")

    legacy_state = legacy_dir / "state"
    legacy_state.mkdir(parents=True, exist_ok=True)
    link = legacy_state / "home_channels.json"
    link.symlink_to(outside)

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    assert migrate_legacy_file("state", "home_channels.json") is False
    assert not (custom_home / "state" / "home_channels.json").exists()


def test_outbound_media_denies_custom_praisonai_home_state(isolated_homes, monkeypatch):
    _fake_home, _legacy_dir, custom_home = isolated_homes
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    secret_file = custom_home / "gateway" / "pairing.json"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("{}", encoding="utf-8")

    from praisonai_bot.bots._outbound_media import (
        MediaDeliveryError,
        OutboundMediaPolicy,
        validate_media_delivery_path,
    )

    policy = OutboundMediaPolicy(allow_roots=[str(custom_home)])
    with pytest.raises(MediaDeliveryError, match="PRAISONAI_HOME/gateway"):
        validate_media_delivery_path(str(secret_file), policy=policy)


def test_migrate_legacy_tolerates_transient_stat_oserror(isolated_homes, monkeypatch):
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_file = legacy_dir / "state" / "hook_idempotency.sqlite"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_bytes(b"")
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    real_stat = Path.stat
    target = custom_home / "state" / "hook_idempotency.sqlite"

    def flaky_stat(self, *args, **kwargs):
        if self == target:
            raise OSError("temporary storage failure")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", flaky_stat)
    # Must degrade cleanly instead of crashing path resolution
    assert resolve_home_path("state", "hook_idempotency.sqlite", migrate_legacy=True) == target


# ── Adversarial review regression tests ──────────────────────────────


def test_resolve_home_path_allows_symlinked_legacy_subdirs(isolated_homes, tmp_path):
    """Symlinked ~/.praisonai/{state,.env,AGENTS.md,gateway/forensics} must not break startup."""
    _fake_home, legacy_dir, _custom_home = isolated_homes
    external = tmp_path / "external_vol"
    (external / "state").mkdir(parents=True)
    (external / "forensics").mkdir(parents=True)
    (external / "dot_env").write_text("GATEWAY_AUTH_TOKEN=tok\n", encoding="utf-8")
    (external / "AGENTS.md").write_text("# Agents\n", encoding="utf-8")

    (legacy_dir / "gateway").mkdir(parents=True)
    (legacy_dir / "state").symlink_to(external / "state")
    (legacy_dir / ".env").symlink_to(external / "dot_env")
    (legacy_dir / "AGENTS.md").symlink_to(external / "AGENTS.md")
    (legacy_dir / "gateway" / "forensics").symlink_to(external / "forensics")

    # PRAISONAI_HOME is unset: default resolution must succeed for all symlinked targets
    assert resolve_home_path("state", "home_channels.json") == legacy_dir / "state" / "home_channels.json"
    assert resolve_home_path(".env") == legacy_dir / ".env"
    assert resolve_home_path("AGENTS.md") == legacy_dir / "AGENTS.md"
    assert resolve_home_path("gateway", "forensics") == legacy_dir / "gateway" / "forensics"

    # Traversal / absolute inputs are still rejected lexically
    for bad in (("..", "escape"), ("state", "..", "..", "escape"), ("a/../../b",), ("~/x",), ("/abs",)):
        with pytest.raises(ValueError):
            resolve_home_path(*bad)


def test_failed_sqlite_backup_does_not_fallback_or_latch_marker(
    isolated_homes, monkeypatch
):
    """A failed SQLite backup must raise, never fall back to shutil.copyfile, and never latch the marker."""
    import shutil
    from praisonai_bot import _paths

    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_db = legacy_dir / "state" / "gateway_outbox.sqlite"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY)")
    conn.commit()
    conn.close()

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    copyfile_called = False
    real_copyfile = shutil.copyfile

    def spy_copyfile(*args, **kwargs):
        nonlocal copyfile_called
        copyfile_called = True
        return real_copyfile(*args, **kwargs)

    def broken_backup(_src, _dst_tmp):
        raise LegacyMigrationError("simulated sqlite backup failure")

    monkeypatch.setattr(shutil, "copyfile", spy_copyfile)
    monkeypatch.setattr(_paths, "_copy_sqlite_consistent", broken_backup)

    with pytest.raises(LegacyMigrationError, match="simulated sqlite backup failure"):
        resolve_home_path("state", "gateway_outbox.sqlite", migrate_legacy=True)

    assert copyfile_called is False
    target_db = custom_home / "state" / "gateway_outbox.sqlite"
    assert not target_db.exists()
    marker = custom_home / "state" / ".legacy_migrated.json"
    assert not marker.exists()


def test_o_excl_fallback_unlinks_partial_dst_on_write_failure(
    isolated_homes, monkeypatch
):
    """When os.link fails and O_EXCL fallback write fails mid-stream, partial dst is unlinked so retry works."""
    import shutil

    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_file = legacy_dir / "state" / "home_channels.json"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"telegram": {"chat_id": "99", "thread_id": None}})
    legacy_file.write_text(payload, encoding="utf-8")

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    def fail_link(_src, _dst):
        raise OSError("hard links unsupported")

    real_copyfileobj = shutil.copyfileobj

    def fail_copyfileobj(src_fh, dst_fh, *args, **kwargs):
        dst_fh.write(b"partial-bytes")
        dst_fh.flush()
        raise OSError("simulated ENOSPC")

    monkeypatch.setattr(os, "link", fail_link)
    monkeypatch.setattr(shutil, "copyfileobj", fail_copyfileobj)

    target_file = custom_home / "state" / "home_channels.json"
    with pytest.raises(LegacyMigrationError, match="simulated ENOSPC"):
        migrate_legacy_file("state", "home_channels.json")

    # Partial dst must be unlinked and marker not latched
    assert not target_file.exists()
    marker = custom_home / "state" / ".legacy_migrated.json"
    assert not marker.exists()

    # Subsequent retry succeeds once write path is healthy
    monkeypatch.setattr(shutil, "copyfileobj", real_copyfileobj)
    assert migrate_legacy_file("state", "home_channels.json") is True
    assert target_file.read_text(encoding="utf-8") == payload


def test_marker_write_failure_is_not_silently_swallowed(isolated_homes, monkeypatch):
    """Marker persistence failures must surface as LegacyMigrationError."""
    from praisonaiagents.utils import atomic_io

    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_file = legacy_dir / "state" / "dead_targets.json"
    legacy_file.parent.mkdir(parents=True, exist_ok=True)
    legacy_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    def fail_atomic_write(*args, **kwargs):
        raise OSError("read-only marker filesystem")

    monkeypatch.setattr(atomic_io, "atomic_write_json", fail_atomic_write)

    with pytest.raises(LegacyMigrationError, match="read-only marker filesystem"):
        migrate_legacy_file("state", "dead_targets.json")


def test_live_legacy_lock_skips_outbox_copy_without_latching_marker(
    isolated_homes, monkeypatch
):
    """If ~/.praisonai holds a live gateway state lock, outbox copy is skipped (no double-delivery)."""
    _fake_home, legacy_dir, custom_home = isolated_homes
    legacy_db = legacy_dir / "state" / "gateway_outbox.sqlite"
    legacy_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, body TEXT)")
    conn.execute("INSERT INTO items (body) VALUES ('pending-msg')")
    conn.commit()
    conn.close()

    # Write a live state lock under ~/.praisonai (parent PID is guaranteed live)
    (legacy_dir / "gateway.state.pid").write_text(
        f"{os.getppid()}\n127.0.0.1\n8765\n0\n\n", encoding="utf-8"
    )
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    from praisonai_bot.gateway.port_utils import has_live_state_lock

    assert has_live_state_lock(legacy_dir) is True
    assert migrate_legacy_file("state", "gateway_outbox.sqlite") is False
    target_db = custom_home / "state" / "gateway_outbox.sqlite"
    assert not target_db.exists()
    marker = custom_home / "state" / ".legacy_migrated.json"
    assert not marker.exists()

    # Once the legacy gateway stops (lock removed), outbox migrates cleanly
    (legacy_dir / "gateway.state.pid").unlink()
    assert has_live_state_lock(legacy_dir) is False
    assert migrate_legacy_file("state", "gateway_outbox.sqlite") is True
    assert target_db.is_file()


@pytest.mark.parametrize(
    "rel_parts,expected_match",
    [
        (("whatsapp", "praisonai_whatsapp.db"), "PRAISONAI_HOME/whatsapp"),
        ((".magic-secret",), "PRAISONAI_HOME/.magic-secret"),
        (("magic-links.json",), "PRAISONAI_HOME/magic-links.json"),
        (("last-link.txt",), "PRAISONAI_HOME/last-link.txt"),
    ],
)
def test_outbound_media_denies_whatsapp_and_root_secrets_under_custom_home(
    isolated_homes, monkeypatch, rel_parts, expected_match
):
    _fake_home, _legacy_dir, custom_home = isolated_homes
    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))

    secret_file = custom_home.joinpath(*rel_parts)
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("sensitive-data", encoding="utf-8")

    from praisonai_bot.bots._outbound_media import (
        MediaDeliveryError,
        OutboundMediaPolicy,
        validate_media_delivery_path,
    )

    policy = OutboundMediaPolicy(allow_roots=[str(custom_home)])
    with pytest.raises(MediaDeliveryError, match=expected_match):
        validate_media_delivery_path(str(secret_file), policy=policy)


def test_migrate_named_kanban_board_env_and_whatsapp_db(isolated_homes, monkeypatch):
    """Named kanban boards, .env, and WhatsApp session DB migrate cleanly into PRAISONAI_HOME."""
    _fake_home, legacy_dir, custom_home = isolated_homes

    # 1. Named kanban board
    legacy_board_db = legacy_dir / "kanban" / "boards" / "eng" / "kanban.db"
    legacy_board_db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(legacy_board_db))
    conn.execute("CREATE TABLE tasks (title TEXT)")
    conn.execute("INSERT INTO tasks (title) VALUES ('ship-bot20')")
    conn.commit()
    conn.close()

    # 2. Legacy .env
    legacy_env = legacy_dir / ".env"
    legacy_env.write_text("BOT20_MIGRATED_TOKEN=from_legacy_env\n", encoding="utf-8")
    if os.name == "posix":
        os.chmod(legacy_env, 0o600)

    # 3. Legacy WhatsApp session DB
    legacy_wa_db = legacy_dir / "whatsapp" / "praisonai_whatsapp.db"
    legacy_wa_db.parent.mkdir(parents=True, exist_ok=True)
    wconn = sqlite3.connect(str(legacy_wa_db))
    wconn.execute("CREATE TABLE sessions (jid TEXT)")
    wconn.execute("INSERT INTO sessions (jid) VALUES ('15551234@s.whatsapp.net')")
    wconn.commit()
    wconn.close()

    monkeypatch.setenv("PRAISONAI_HOME", str(custom_home))
    monkeypatch.delenv("BOT20_MIGRATED_TOKEN", raising=False)

    # Named kanban board migrates on access
    from praisonai_bot.kanban.paths import get_kanban_db_path, list_available_boards

    migrated_board = get_kanban_db_path(board="eng")
    assert migrated_board == custom_home / "kanban" / "boards" / "eng" / "kanban.db"
    assert migrated_board.is_file()
    bconn = sqlite3.connect(str(migrated_board))
    try:
        assert bconn.execute("SELECT title FROM tasks").fetchall() == [("ship-bot20",)]
    finally:
        bconn.close()
    assert "eng" in list_available_boards()

    # .env migrates on gateway env load
    from praisonai_bot.cli.features.gateway import _load_praisonai_env_file

    loaded = _load_praisonai_env_file()
    assert loaded.get("BOT20_MIGRATED_TOKEN") == "from_legacy_env"
    assert (custom_home / ".env").is_file()
    if os.name == "posix":
        assert stat.S_IMODE((custom_home / ".env").stat().st_mode) == 0o600

    # WhatsApp session DB migrates on adapter init
    from praisonai_bot.bots._whatsapp_web_adapter import WhatsAppWebAdapter

    adapter = WhatsAppWebAdapter()
    migrated_wa = Path(adapter._get_db_path())
    assert migrated_wa == custom_home / "whatsapp" / "praisonai_whatsapp.db"
    assert migrated_wa.is_file()
    w2 = sqlite3.connect(str(migrated_wa))
    try:
        assert w2.execute("SELECT jid FROM sessions").fetchall() == [
            ("15551234@s.whatsapp.net",)
        ]
    finally:
        w2.close()


def test_daemon_service_configs_export_praisonai_home_when_set(
    isolated_homes, monkeypatch, tmp_path
):
    """launchd, systemd, and Windows daemon configs propagate PRAISONAI_HOME when set."""
    import plistlib
    from praisonai_bot import daemon
    from praisonai_bot.daemon import launchd, systemd, windows

    monkeypatch.setattr(daemon, "stop_timeout_seconds", lambda _path: 60)
    cfg = str(tmp_path / "bot.yaml")

    # Unset: PRAISONAI_HOME should not be written into service configs
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    plist_unset = plistlib.loads(launchd._generate_plist(cfg).encode("utf-8"))
    assert "PRAISONAI_HOME" not in plist_unset["EnvironmentVariables"]
    assert "PRAISONAI_HOME=" not in systemd._generate_unit(cfg)
    assert "PRAISONAI_HOME=" not in windows._generate_startup_script(cfg)

    # Set: PRAISONAI_HOME is exported cleanly in all three service configs
    custom = str(tmp_path / "srv home")
    monkeypatch.setenv("PRAISONAI_HOME", custom)

    plist_set = plistlib.loads(launchd._generate_plist(cfg).encode("utf-8"))
    assert plist_set["EnvironmentVariables"]["PRAISONAI_HOME"] == custom

    unit_set = systemd._generate_unit(cfg)
    assert f'Environment="PRAISONAI_HOME={custom}"' in unit_set

    script_set = windows._generate_startup_script(cfg)
    assert f'set "PRAISONAI_HOME={custom}"' in script_set

    # Unsafe characters in PRAISONAI_HOME are rejected by all generators
    monkeypatch.setenv("PRAISONAI_HOME", "/tmp/bad\nExecStartPre=/bin/sh")
    for gen in (launchd._generate_plist, systemd._generate_unit, windows._generate_startup_script):
        with pytest.raises(ValueError, match="PRAISONAI_HOME"):
            gen(cfg)


def test_kanban_paths_and_migration_work_without_praisonaiagents(tmp_path):
    """Cross-language TS kanban tests import praisonai_bot.kanban without praisonaiagents."""
    import subprocess
    import sys

    bot_src = Path(__file__).resolve().parents[3]
    home = tmp_path / "custom-home"
    code = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'praisonaiagents' or fullname.startswith('praisonaiagents.'):\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "sys.meta_path.insert(0, _Block())\n"
        "from praisonai_bot.kanban.paths import get_kanban_db_path\n"
        "p = get_kanban_db_path()\n"
        "assert str(p).endswith('kanban.db'), p\n"
    )
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(bot_src), "PRAISONAI_HOME": str(home), "HOME": str(tmp_path)}
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

