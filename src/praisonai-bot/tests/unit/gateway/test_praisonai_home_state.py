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
