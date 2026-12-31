"""PRAISONAI_HOME moves the state of the gateway and the kanban board."""

import json
import plistlib
import sqlite3
from pathlib import Path

import pytest

from praisonai_bot._home import adopted, praisonai_home
from praisonai_bot.bots._whatsapp_web_adapter import default_creds_dir
from praisonai_bot.gateway.lifecycle_ledger import default_sentinel_path
from praisonai_bot.gateway.pairing import PairingStore, default_store_dir
from praisonai_bot.gateway.preflight import _metrics_baseline_path, default_log_path
from praisonai_bot.bots._idempotency import hook_db_path
from praisonai_bot.bots.delivery import ChannelDirectory
from praisonai_bot.cli.commands.gateway import _resolve_outbox_path
from praisonai_bot.gateway.home_channels import HomeChannelRegistry
from praisonai_bot.gateway.port_utils import GatewayPIDLock, resolve_state_dir
from praisonai_bot.gateway.push_delivery import _default_sqlite_path
from praisonai_bot.kanban.paths import get_kanban_boards_dir, get_kanban_db_path
from praisonai_bot.scheduler._handoff import outbox_path
from praisonai_bot.scheduler._standalone_sender import _home_from_registry

PATHS = {
    "": resolve_state_dir,
    "gateway-h-1.pid": lambda: GatewayPIDLock(host="h", port=1).lock_file,
    "state/gateway_outbox.sqlite": outbox_path,
    "state/gateway_outbox.sqlite ": lambda: Path(_resolve_outbox_path(None)),
    "state/push_delivery.sqlite": _default_sqlite_path,
    "state/hook_idempotency.sqlite": hook_db_path,
    "state/home_channels.json": lambda: HomeChannelRegistry()._persist_path,
    "state/channel_directory.json": lambda: ChannelDirectory()._persist_path,
    "state/channel_aliases.json": lambda: ChannelDirectory()._aliases_path,
    "kanban.db": get_kanban_db_path,
    "kanban/boards": get_kanban_boards_dir,
    "kanban/boards/work/kanban.db": lambda: get_kanban_db_path("work"),
    "gateway": lambda: Path(default_store_dir()),
    "gateway/lifecycle.json": lambda: Path(default_sentinel_path()),
    "logs/bot-stderr.log": lambda: Path(default_log_path()),
    "state/inbound_metrics_baseline.json": lambda: Path(_metrics_baseline_path()),
    "whatsapp": lambda: Path(default_creds_dir()),
}


@pytest.fixture
def old(tmp_path, monkeypatch):
    """The user's ~/.praisonai, with PRAISONAI_HOME not set."""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "user"))
    for name in ("PRAISONAI_HOME", "PRAISONAI_KANBAN_BOARD", "PRAISONAI_KANBAN_DB", "PRAISONAI_OUTBOX_PATH"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("praisonai_bot.bots._whatsapp_web_adapter.DEFAULT_CREDS_DIR",
                        str(tmp_path / "user" / ".praisonai" / "whatsapp"))
    return tmp_path / "user" / ".praisonai"


@pytest.fixture
def new(old, tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.mark.parametrize("relative", PATHS)
def test_default_paths_stay_in_the_home_folder(old, relative):
    assert PATHS[relative]() == old / relative.strip()


@pytest.mark.parametrize("relative", PATHS)
def test_praisonai_home_moves_every_path(new, old, relative):
    assert PATHS[relative]() == new / relative.strip()
    assert not old.exists()


def test_tilde_in_praisonai_home(monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", "~/data")
    assert praisonai_home() == Path("~/data").expanduser()


def _write_home_channel(folder, chat_id):
    (folder / "state").mkdir(parents=True, exist_ok=True)
    (folder / "state" / "home_channels.json").write_text(json.dumps({"telegram": {"chat_id": chat_id}}))


def test_home_channels_are_taken_over_once(new, old):
    _write_home_channel(old, "1")
    assert _home_from_registry("telegram") == ("1", "")
    _write_home_channel(old, "2")
    assert _home_from_registry("telegram") == ("1", "")
    assert HomeChannelRegistry().get_home("telegram")[0] == "1"
    assert (old / "state" / "home_channels.json").exists()


def test_board_is_taken_over_with_rows_from_the_write_ahead_log(new, old):
    old.mkdir(parents=True)
    source = sqlite3.connect(old / "kanban.db")
    source.execute("PRAGMA journal_mode=WAL")
    source.execute("CREATE TABLE t (x)")
    source.execute("INSERT INTO t VALUES (7)")
    source.commit()  # still open, so the row is only in the -wal file
    copy = sqlite3.connect(get_kanban_db_path())
    assert copy.execute("SELECT x FROM t").fetchall() == [(7,)]
    copy.close()
    source.close()


def test_queue_and_lock_are_not_taken_over(new, old):
    (old / "state").mkdir(parents=True)
    (old / "state" / "gateway_outbox.sqlite").write_text("old queue")
    (old / "gateway.state.pid").write_text("1")
    assert not outbox_path().exists()
    assert not (resolve_state_dir() / "gateway.state.pid").exists()


def test_a_file_that_cannot_be_copied_is_reported(new, old, caplog):
    old.mkdir(parents=True)
    (old / "kanban.db").write_text("this is not a database, and it is long enough to be read as one" * 20)
    assert adopted("kanban.db") == new / "kanban.db"
    assert "Could not copy" in caplog.text
    assert list(new.iterdir()) == []


@pytest.mark.parametrize("home", [None, "/srv/gate way&b"])
def test_an_installed_service_keeps_praisonai_home(old, monkeypatch, tmp_path, home):
    from praisonai_bot.daemon import launchd, systemd, windows

    monkeypatch.setattr(launchd, "_log_dir", lambda: "/logs")
    config = str(tmp_path / "bot.yaml")
    make = (systemd._generate_unit, launchd._generate_plist, windows._generate_startup_script)
    plain = [generate(config) for generate in make]
    if home is None:
        assert not any("PRAISONAI_HOME" in text for text in plain)
        return
    monkeypatch.setenv("PRAISONAI_HOME", home)
    unit, plist, script = (generate(config) for generate in make)
    assert f'Environment="PRAISONAI_HOME={home}"\n' in unit
    assert plistlib.loads(plist.encode())["EnvironmentVariables"]["PRAISONAI_HOME"] == home
    assert f'set "PRAISONAI_HOME={home}"\n' in script
    assert unit.replace(f'Environment="PRAISONAI_HOME={home}"\n', "") == plain[0]


def test_a_paired_chat_is_still_paired_in_the_new_folder(old, tmp_path, monkeypatch):
    monkeypatch.delenv("PRAISONAI_GATEWAY_SECRET", raising=False)
    store = PairingStore()
    store.verify_and_pair(store.generate_code(channel_type="telegram"), "chat1", "telegram")
    assert store.is_paired("chat1", "telegram")
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "data"))
    assert PairingStore().is_paired("chat1", "telegram")


def test_an_older_whatsapp_login_is_used_where_it_is(new, old, monkeypatch):
    monkeypatch.setattr("praisonai_bot.bots._whatsapp_web_adapter.DEFAULT_CREDS_DIR", str(old / "whatsapp"))
    (old / "whatsapp").mkdir(parents=True)
    assert default_creds_dir() == str(old / "whatsapp")
    assert not (new / "whatsapp").exists()
